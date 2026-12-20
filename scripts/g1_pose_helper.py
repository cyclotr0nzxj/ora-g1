#!/usr/bin/env python3
"""Safe staged pose helper for the real Galbot G1 via galbot_sdk 1.10.0.

Strictly Python 3.8 compatible (stdlib + lazy ``galbot_sdk.g1`` import only;
zero external dependencies). Defaults to ``--dry-run`` and sends ZERO motion
commands unless ``--execute`` is explicitly passed.

Verified ``galbot_sdk 1.10.0`` signature (from ``galbot_sdk/g1/__init__.pyi``):
    robot.set_joint_positions(
        joint_positions=...,   # Sequence[float], radians
        joint_groups=...,      # Sequence[str], e.g. ["leg"], ["head"], ["left_arm"], ["right_arm"]
        joint_names=...,       # Sequence[str], takes priority over joint_groups
        is_blocking=True,      # bool
        speed_rad_s=0.08,      # float, hard-capped <= 0.15 rad/s here
        timeout_s=20.0,        # float, blocking timeout in seconds
    ) -> ControlStatus
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

MAX_SPEED_DEFAULT: float = 0.08
MAX_SPEED_HARD_CAP: float = 0.15
HEAD_TEST_DELTA_RAD: float = 0.05
LEG_MID_TARGET: Tuple[float, ...] = (0.35, 0.90, 0.55, 0.0, 0.0)
CROUCH_SAFE_TARGET: Tuple[float, ...] = (0.07, 0.23, 0.16, 0.0, 0.0)

DEFAULT_CONFIG_PATH: Path = Path("g1_ora/config/g1_station.json")

STAGES: Tuple[str, ...] = (
    "status",
    "head-test",
    "head-down",
    "leg-mid",
    "leg-raised",
    "arms-home",
    "crouch-safe",
)

GROUP_JOINT_NAMES: Dict[str, Tuple[str, ...]] = {
    "leg": tuple("leg_joint%d" % i for i in range(1, 6)),
    "head": ("head_joint1", "head_joint2"),
    "left_arm": tuple("left_arm_joint%d" % i for i in range(1, 8)),
    "right_arm": tuple("right_arm_joint%d" % i for i in range(1, 8)),
}

GROUP_ORDER: Tuple[str, ...] = ("leg", "head", "left_arm", "right_arm")

# Joint limits clamped inside G1 MJCF limits:
# /home/galbot/galbot_ws/src/galbot_one_golf_description/mjcf/galbot_one_golf_fixed_base.xml
# Leg/head use the conservative bounds specified for safe hardware operation;
# arm bounds are rounded inward (4 decimals) from the exact MJCF ranges:
#   left/right_arm_joint1: [-3.00432619, 3.00432619]
#   left/right_arm_joint2: [-1.608062789, 1.608062789]
#   left/right_arm_joint3: [-2.916972222, 2.916972222]
#   left_arm_joint4:       [-2.5679938779914946, 1.869862177]
#   right_arm_joint4:      [-1.869862177, 2.5679938779914946]
#   left/right_arm_joint5: [-2.916972222, 2.916972222]
#   left_arm_joint6:       [-0.8226646259971648, 0.7353981633974483]
#   right_arm_joint6:      [-0.7353981633974483, 0.8226646259971648]
#   left/right_arm_joint7: [-1.538202778, 1.538202778]
JOINT_LIMITS: Dict[str, Tuple[float, float]] = {
    "leg_joint1": (0.0, 0.93),
    "leg_joint2": (0.0, 2.55),
    "leg_joint3": (0.0, 2.30),
    "leg_joint4": (-1.55, 1.55),
    "leg_joint5": (-0.15, 0.15),
    "head_joint1": (-1.50, 1.50),
    "head_joint2": (-0.21, 0.49),
    "left_arm_joint1": (-3.0043, 3.0043),
    "left_arm_joint2": (-1.6080, 1.6080),
    "left_arm_joint3": (-2.9169, 2.9169),
    "left_arm_joint4": (-2.5679, 1.8698),
    "left_arm_joint5": (-2.9169, 2.9169),
    "left_arm_joint6": (-0.8226, 0.7353),
    "left_arm_joint7": (-1.5382, 1.5382),
    "right_arm_joint1": (-3.0043, 3.0043),
    "right_arm_joint2": (-1.6080, 1.6080),
    "right_arm_joint3": (-2.9169, 2.9169),
    "right_arm_joint4": (-1.8698, 2.5679),
    "right_arm_joint5": (-2.9169, 2.9169),
    "right_arm_joint6": (-0.7353, 0.8226),
    "right_arm_joint7": (-1.5382, 1.5382),
}


def validate_max_speed(max_speed: float) -> float:
    """Validate speed is finite, positive, and <= MAX_SPEED_HARD_CAP."""
    value = float(max_speed)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            "Invalid --max-speed %r: must be a finite value > 0 and <= %.2f rad/s"
            % (max_speed, MAX_SPEED_HARD_CAP)
        )
    if value > MAX_SPEED_HARD_CAP + 1e-12:
        raise ValueError(
            "Refusing --max-speed %.4f rad/s: exceeds hard safety cap %.2f rad/s"
            % (value, MAX_SPEED_HARD_CAP)
        )
    return value


def clamp_group_positions(
    group: str,
    positions: Sequence[float],
) -> Tuple[List[float], List[Dict[str, Any]]]:
    """Clamp joint positions for a single group to safe G1 MJCF limits."""
    if group not in GROUP_JOINT_NAMES:
        raise ValueError("Unknown joint group %r (expected one of %s)" % (group, GROUP_ORDER))
    names = GROUP_JOINT_NAMES[group]
    if len(positions) != len(names):
        raise ValueError(
            "Group %r expects %d joint values, got %d" % (group, len(names), len(positions))
        )

    clamped: List[float] = []
    events: List[Dict[str, Any]] = []
    for name, raw_val in zip(names, positions):
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError("Non-finite target value %r for joint %s" % (raw_val, name))
        lo, hi = JOINT_LIMITS[name]
        if val < lo:
            clamped_val = lo
            events.append({"joint": name, "raw": val, "clamped": clamped_val, "limit": [lo, hi]})
        elif val > hi:
            clamped_val = hi
            events.append({"joint": name, "raw": val, "clamped": clamped_val, "limit": [lo, hi]})
        else:
            clamped_val = val
        clamped.append(clamped_val)
    return clamped, events


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load station JSON config using stdlib json."""
    with open(str(config_path), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("Config %s must contain a JSON object" % config_path)
    return data


def _extract_arm_homes_from_config(cfg: Dict[str, Any]) -> Tuple[List[float], List[float]]:
    """Extract 7-DoF left/right arm home poses from cfg['home_profiles']['raised']."""
    profiles = cfg.get("home_profiles")
    if not isinstance(profiles, dict) or "raised" not in profiles:
        raise KeyError("Config missing home_profiles.raised")
    home = profiles["raised"]
    if not isinstance(home, list):
        raise ValueError("home_profiles.raised must be a list")
    if len(home) == 16:
        left_arm = [float(x) for x in home[0:7]]
        right_arm = [float(x) for x in home[8:15]]
    elif len(home) == 14:
        left_arm = [float(x) for x in home[0:7]]
        right_arm = [float(x) for x in home[7:14]]
    else:
        raise ValueError(
            "home_profiles.raised must have 16 (with grippers) or 14 elements, got %d" % len(home)
        )
    return left_arm, right_arm


def build_stage_plan(
    stage: str,
    cfg: Dict[str, Any],
    current_positions: Dict[str, List[float]],
    arm: str = "both",
) -> List[Dict[str, Any]]:
    """Build ordered, clamped motion steps for the requested stage."""
    if stage not in STAGES:
        raise ValueError("Unknown stage %r (expected one of %s)" % (stage, STAGES))
    if arm not in ("left", "right", "both"):
        raise ValueError("Invalid --arm %r (expected 'left', 'right', or 'both')" % (arm,))

    raw_steps: List[Tuple[str, List[float]]] = []

    if stage == "status":
        return []
    elif stage == "head-test":
        cur_head = current_positions.get("head")
        if cur_head is None or len(cur_head) != 2:
            raise ValueError("Current head positions unavailable for head-test")
        raw_steps.append(("head", [float(cur_head[0]), float(cur_head[1]) + HEAD_TEST_DELTA_RAD]))
    elif stage == "head-down":
        head_q = cfg.get("head_q")
        if not isinstance(head_q, list) or len(head_q) != 2:
            raise ValueError("Config missing valid 2-element head_q")
        raw_steps.append(("head", [float(x) for x in head_q]))
    elif stage == "leg-mid":
        raw_steps.append(("leg", [float(x) for x in LEG_MID_TARGET]))
    elif stage == "leg-raised":
        leg_profiles = cfg.get("leg_profiles")
        if not isinstance(leg_profiles, dict) or "raised" not in leg_profiles:
            raise KeyError("Config missing leg_profiles.raised")
        leg_q = leg_profiles["raised"]
        if not isinstance(leg_q, list) or len(leg_q) != 5:
            raise ValueError("Config leg_profiles.raised must have 5 elements")
        raw_steps.append(("leg", [float(x) for x in leg_q]))
    elif stage == "arms-home":
        left_arm, right_arm = _extract_arm_homes_from_config(cfg)
        if arm in ("left", "both"):
            raw_steps.append(("left_arm", left_arm))
        if arm in ("right", "both"):
            raw_steps.append(("right_arm", right_arm))
    elif stage == "crouch-safe":
        raw_steps.append(("leg", [float(x) for x in CROUCH_SAFE_TARGET]))

    plan: List[Dict[str, Any]] = []
    for group, raw_target in raw_steps:
        clamped_target, clamped_events = clamp_group_positions(group, raw_target)
        cur = current_positions.get(group)
        if cur is not None and len(cur) == len(clamped_target):
            deltas = [abs(t - c) for t, c in zip(clamped_target, cur)]
            max_delta = max(deltas) if deltas else 0.0
        else:
            max_delta = None
        plan.append(
            {
                "group": group,
                "joint_names": list(GROUP_JOINT_NAMES[group]),
                "current": list(cur) if cur is not None else None,
                "raw_target": [round(x, 6) for x in raw_target],
                "target": [round(x, 6) for x in clamped_target],
                "clamped": clamped_events,
                "max_delta_rad": round(max_delta, 6) if max_delta is not None else None,
            }
        )
    return plan


def compute_step_timeout(
    max_delta_rad: Optional[float],
    max_speed: float,
    explicit_timeout_s: Optional[float] = None,
) -> float:
    """Compute a conservative blocking timeout in seconds for one motion step."""
    if explicit_timeout_s is not None:
        t = float(explicit_timeout_s)
        if not math.isfinite(t) or t <= 0.0:
            raise ValueError("Invalid --timeout %r: must be finite and > 0" % (explicit_timeout_s,))
        return t
    if max_delta_rad is None:
        return 20.0
    est = (float(max_delta_rad) / float(max_speed)) + 8.0
    return max(15.0, min(60.0, round(est, 2)))


def _load_galbot_sdk_g1() -> Any:
    """Lazily import ``galbot_sdk.g1`` only when connecting to live hardware."""
    return importlib.import_module("galbot_sdk.g1")


def _read_group_positions(robot: Any, group: str, expected_len: int) -> Optional[List[float]]:
    """Read one joint group's positions via ``get_joint_positions(joint_groups=[...])``."""
    try:
        res = robot.get_joint_positions([group], [])
    except TypeError:
        res = robot.get_joint_positions([group])
    if isinstance(res, dict):
        vals = res.get(group)
    else:
        vals = res
    if vals is None:
        return None
    out = [float(x) for x in vals]
    if len(out) != expected_len:
        return None
    return out


def read_all_positions(
    robot: Any,
    wait_s: float = 3.0,
    poll_s: float = 0.2,
) -> Dict[str, List[float]]:
    """Read current positions for leg, head, left_arm, right_arm with brief startup retry."""
    deadline = time.monotonic() + max(0.0, float(wait_s))
    positions: Dict[str, List[float]] = {}
    while True:
        for group in GROUP_ORDER:
            if group in positions:
                continue
            vals = _read_group_positions(robot, group, len(GROUP_JOINT_NAMES[group]))
            if vals is not None:
                positions[group] = vals
        if len(positions) == len(GROUP_ORDER) or time.monotonic() >= deadline:
            break
        time.sleep(max(0.01, float(poll_s)))
    return positions


def read_robot_meta(robot: Any) -> Dict[str, Any]:
    """Best-effort read-only metadata: is_running, active controllers, device info."""
    meta: Dict[str, Any] = {}
    is_running_fn = getattr(robot, "is_running", None)
    if callable(is_running_fn):
        try:
            meta["is_running"] = bool(is_running_fn())
        except Exception as exc:
            meta["is_running_error"] = str(exc)

    active_ctrls: Dict[str, str] = {}
    get_ctrl_fn = getattr(robot, "get_active_controller", None)
    if callable(get_ctrl_fn):
        for group in GROUP_ORDER:
            try:
                active_ctrls[group] = str(get_ctrl_fn(group))
            except Exception as exc:
                active_ctrls[group] = "error: %s" % exc
    if active_ctrls:
        meta["active_controllers"] = active_ctrls

    get_dev_fn = getattr(robot, "get_device_information", None)
    if callable(get_dev_fn):
        try:
            dev = get_dev_fn()
            if isinstance(dev, dict):
                meta["device"] = {str(k): str(v) for k, v in dev.items()}
        except Exception as exc:
            meta["device_error"] = str(exc)
    return meta


def _is_control_success(status: Any, sdk: Any) -> bool:
    ctrl_status = getattr(sdk, "ControlStatus", None)
    success = getattr(ctrl_status, "SUCCESS", None) if ctrl_status is not None else None
    if success is not None and status == success:
        return True
    if hasattr(status, "name") and str(status.name) == "SUCCESS":
        return True
    return False


def _format_status(status: Any) -> str:
    if hasattr(status, "name"):
        return str(status.name)
    return str(status)


def _shutdown_robot(robot: Any) -> None:
    for meth in ("request_shutdown", "wait_for_shutdown", "destroy"):
        fn = getattr(robot, meth, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safe staged G1 pose helper (defaults to --dry-run; zero motion unless --execute)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to g1_station.json (default: %(default)s)",
    )
    parser.add_argument(
        "--stage",
        choices=STAGES,
        default="status",
        help="Target stage to inspect or execute (default: %(default)s)",
    )
    parser.add_argument(
        "--arm",
        choices=("left", "right", "both"),
        default="both",
        help="Arm selection for --stage arms-home (default: %(default)s)",
    )
    parser.add_argument(
        "--max-speed",
        type=float,
        default=MAX_SPEED_DEFAULT,
        help=f"Max joint speed in rad/s (default: {MAX_SPEED_DEFAULT:.2f}, hard cap: {MAX_SPEED_HARD_CAP:.2f})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Optional blocking timeout in seconds per step (auto-computed if omitted)",
    )
    parser.add_argument(
        "--wait-ready-s",
        type=float,
        default=3.0,
        help="Seconds to wait for initial joint state readout after init (default: %(default)s)",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Read current state and print clamped plan without sending any motion (default)",
    )
    mode_group.add_argument(
        "--execute",
        action="store_true",
        help="Actually call GalbotRobot.set_joint_positions() for the selected stage",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    sdk_loader: Optional[Callable[[], Any]] = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        max_speed = validate_max_speed(args.max_speed)
    except ValueError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2

    if args.timeout is not None:
        try:
            compute_step_timeout(None, max_speed, explicit_timeout_s=args.timeout)
        except ValueError as exc:
            print("ERROR: %s" % exc, file=sys.stderr)
            return 2

    try:
        cfg = load_config(args.config)
    except Exception as exc:
        print("ERROR: failed to load config %s: %s" % (args.config, exc), file=sys.stderr)
        return 2

    execute = bool(args.execute)
    loader = sdk_loader if sdk_loader is not None else _load_galbot_sdk_g1

    sdk: Any = None
    robot: Any = None
    initialized = False
    try:
        sdk = loader()
        robot = sdk.GalbotRobot()
        # Use empty sensor set (joints only) per coexistence requirement.
        ok = robot.init(set())
        if ok is False:
            print("ERROR: GalbotRobot.init(set()) returned False", file=sys.stderr)
            return 3
        initialized = True

        positions = read_all_positions(robot, wait_s=args.wait_ready_s)
        meta = read_robot_meta(robot)

        if args.stage != "status" and not positions:
            print("ERROR: failed to read any joint positions from GalbotRobot", file=sys.stderr)
            return 4

        plan = build_stage_plan(
            stage=args.stage,
            cfg=cfg,
            current_positions=positions,
            arm=args.arm,
        )

        report: Dict[str, Any] = {
            "mode": "execute" if execute else "dry-run",
            "stage": args.stage,
            "arm": args.arm,
            "max_speed_rad_s": max_speed,
            "init_sensors": "set()",
            "meta": meta,
            "current_positions": {
                g: [round(x, 6) for x in positions[g]] for g in GROUP_ORDER if g in positions
            },
            "steps": [],
        }

        if args.stage == "status":
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if len(positions) == len(GROUP_ORDER) else 4

        exit_code = 0
        for step in plan:
            timeout_s = compute_step_timeout(
                step["max_delta_rad"], max_speed, explicit_timeout_s=args.timeout
            )
            step_out = dict(step)
            step_out["timeout_s"] = timeout_s
            step_out["speed_rad_s"] = max_speed
            if step["max_delta_rad"] is not None:
                step_out["est_duration_s"] = round(step["max_delta_rad"] / max_speed, 2)

            if not execute:
                step_out["executed"] = False
                step_out["sdk_status"] = "DRY_RUN"
                report["steps"].append(step_out)
                continue

            status = robot.set_joint_positions(
                joint_positions=step["target"],
                joint_groups=[step["group"]],
                joint_names=[],
                is_blocking=True,
                speed_rad_s=float(max_speed),
                timeout_s=float(timeout_s),
            )
            ok_status = _is_control_success(status, sdk)
            step_out["executed"] = True
            step_out["sdk_status"] = _format_status(status)
            step_out["success"] = ok_status
            report["steps"].append(step_out)
            if not ok_status:
                exit_code = 5
                break

        print(json.dumps(report, indent=2, ensure_ascii=False))
        return exit_code
    except ValueError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2
    except Exception as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 1
    finally:
        if robot is not None and initialized:
            _shutdown_robot(robot)


if __name__ == "__main__":
    sys.exit(main())
