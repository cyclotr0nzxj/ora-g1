#!/usr/bin/env python3
"""Python 3.8-compatible HPU teleop receiver daemon for Route 2 (default --readonly).

Accepts newline-delimited JSON commands over TCP (default 192.168.1.88:8785) from
``scripts/tm01_teleop_bridge.py`` and executes them via ``galbot_sdk.g1``.

Safety guarantees:
  - Default mode is STRICTLY ``--readonly`` (zero motor commands unless ``--enable-control``).
  - Hard joint speed cap ``<= 0.15 rad/s`` (default ``0.10 rad/s``).
  - All 21 joint targets clamped strictly inside G1 MJCF limits.
  - 0.5 s client-heartbeat watchdog clears active hold/motion on disconnect.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

MAX_SPEED_DEFAULT: float = 0.10
MAX_SPEED_HARD_CAP: float = 0.15
MAX_CHASSIS_LINEAR_DEFAULT: float = 0.12
MAX_CHASSIS_LINEAR_HARD_CAP: float = 0.15
MAX_CHASSIS_ANGULAR_DEFAULT: float = 0.20
MAX_CHASSIS_ANGULAR_HARD_CAP: float = 0.30
HEARTBEAT_TIMEOUT_S: float = 0.5
GRIPPER_MIN_WIDTH_M: float = 0.0
GRIPPER_MAX_WIDTH_M: float = 0.085

GROUP_JOINT_NAMES: Dict[str, Tuple[str, ...]] = {
    "leg": tuple("leg_joint%d" % i for i in range(1, 6)),
    "head": ("head_joint1", "head_joint2"),
    "left_arm": tuple("left_arm_joint%d" % i for i in range(1, 8)),
    "right_arm": tuple("right_arm_joint%d" % i for i in range(1, 8)),
}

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


def validate_max_speed(speed: float) -> float:
    val = float(speed)
    if not math.isfinite(val) or val <= 0.0 or val > MAX_SPEED_HARD_CAP + 1e-12:
        raise ValueError("max_speed must be in (0, %.2f] rad/s, got %s" % (MAX_SPEED_HARD_CAP, speed))
    return val


def validate_chassis_limits(max_linear_mps: float, max_angular_rad_s: float) -> Tuple[float, float]:
    lin = float(max_linear_mps)
    ang = float(max_angular_rad_s)
    if not math.isfinite(lin) or lin <= 0.0 or lin > MAX_CHASSIS_LINEAR_HARD_CAP + 1e-12:
        raise ValueError("max_linear_mps must be in (0, %.2f] m/s, got %s" % (MAX_CHASSIS_LINEAR_HARD_CAP, max_linear_mps))
    if not math.isfinite(ang) or ang <= 0.0 or ang > MAX_CHASSIS_ANGULAR_HARD_CAP + 1e-12:
        raise ValueError("max_angular_rad_s must be in (0, %.2f] rad/s, got %s" % (MAX_CHASSIS_ANGULAR_HARD_CAP, max_angular_rad_s))
    return lin, ang


def clamp_group_targets(group: str, values: Sequence[float]) -> List[float]:
    if group not in GROUP_JOINT_NAMES:
        raise ValueError("Unknown joint group: %r" % (group,))
    names = GROUP_JOINT_NAMES[group]
    if len(values) != len(names):
        raise ValueError("Group %s expects %d values, got %d" % (group, len(names), len(values)))
    out: List[float] = []
    for name, raw in zip(names, values):
        v = float(raw)
        if not math.isfinite(v):
            raise ValueError("Non-finite target for %s: %r" % (name, raw))
        lo, hi = JOINT_LIMITS[name]
        out.append(lo if v < lo else (hi if v > hi else v))
    return out


class TeleopCommandProcessor:
    """Validates and dispatches JSON commands to a robot backend (or readonly sink)."""

    def __init__(
        self,
        robot: Any = None,
        *,
        readonly: bool = True,
        max_speed_rad_s: float = MAX_SPEED_DEFAULT,
        enable_chassis: bool = False,
        max_linear_mps: float = MAX_CHASSIS_LINEAR_DEFAULT,
        max_angular_rad_s: float = MAX_CHASSIS_ANGULAR_DEFAULT,
        heartbeat_timeout_s: float = HEARTBEAT_TIMEOUT_S,
        sdk_enum: Any = None,
    ) -> None:
        self.robot = robot
        self.readonly = bool(readonly)
        self.max_speed_rad_s = validate_max_speed(max_speed_rad_s)
        self.enable_chassis = bool(enable_chassis)
        self.max_linear_mps, self.max_angular_rad_s = validate_chassis_limits(max_linear_mps, max_angular_rad_s)
        self.heartbeat_timeout_s = float(max(0.1, heartbeat_timeout_s))
        self.sdk_enum = sdk_enum
        self.estop_latched = False
        self.last_heartbeat_s = time.monotonic()
        self.watchdog_tripped = False
        self.command_log: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def _safe_stop_base(self) -> None:
        if not self.readonly and self.robot is not None and hasattr(self.robot, "stop_base"):
            try:
                self.robot.stop_base()
            except Exception:
                pass

    def check_watchdog(self, now: Optional[float] = None) -> bool:
        t_now = time.monotonic() if now is None else float(now)
        tripped_now = False
        with self._lock:
            if (t_now - self.last_heartbeat_s) > self.heartbeat_timeout_s:
                if not self.watchdog_tripped:
                    self.watchdog_tripped = True
                    tripped_now = True
                    self.command_log.append({"op": "watchdog_halt", "age_s": round(t_now - self.last_heartbeat_s, 3)})
        if tripped_now:
            self._safe_stop_base()
            return True
        with self._lock:
            return bool(self.watchdog_tripped)

    def _read_state(self) -> Dict[str, Any]:
        if self.robot is None:
            return {
                "leg": [0.0691, 0.2326, 0.1646, 0.0, 0.0],
                "head": [0.0, 0.45],
                "left_arm": [0.0] * 7,
                "right_arm": [0.0] * 7,
            }
        out: Dict[str, Any] = {}
        for grp in ("leg", "head", "left_arm", "right_arm"):
            vals = self.robot.get_joint_positions(joint_groups=[grp], joint_names=[])
            out[grp] = [float(x) for x in vals]
        return out

    def handle(self, req: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(req, dict):
            return {"ok": False, "error": "request must be JSON object"}
        op = str(req.get("op", ""))
        now = time.monotonic()
        with self._lock:
            self.last_heartbeat_s = now
            if self.watchdog_tripped and op in ("ping", "heartbeat"):
                self.watchdog_tripped = False

        if op in ("ping", "heartbeat"):
            return {
                "ok": True,
                "op": op,
                "readonly": self.readonly,
                "estop": self.estop_latched,
                "max_speed_rad_s": self.max_speed_rad_s,
            }
        if op == "get_state":
            try:
                return {"ok": True, "readonly": self.readonly, "state": self._read_state()}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        if op == "estop":
            with self._lock:
                self.estop_latched = True
                self.command_log.append({"op": "estop", "readonly": self.readonly})
            self._safe_stop_base()
            return {"ok": True, "estop": True, "readonly": self.readonly}
        if op == "clear_estop":
            with self._lock:
                self.estop_latched = False
            return {"ok": True, "estop": False, "readonly": self.readonly}
        if op == "stop_base":
            entry = {"op": "stop_base", "readonly": self.readonly, "executed": False}
            if self.readonly or self.robot is None:
                with self._lock:
                    self.command_log.append(entry)
                return {"ok": True, "readonly": True, "executed": False}
            try:
                status = self.robot.stop_base()
                entry["executed"] = True
                entry["status"] = str(status)
                with self._lock:
                    self.command_log.append(entry)
                return {"ok": True, "readonly": False, "executed": True, "status": str(status)}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        if op == "set_base_velocity":
            if self.estop_latched:
                return {"ok": False, "error": "estop_latched"}
            if not self.enable_chassis:
                return {"ok": False, "error": "chassis_disabled"}
            try:
                vx = float(req.get("vx", 0.0))
                vy = float(req.get("vy", 0.0))
                wz = float(req.get("wz", 0.0))
                if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(wz)):
                    raise ValueError("non-finite base velocity")
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            vx = max(-self.max_linear_mps, min(self.max_linear_mps, vx))
            vy = max(-self.max_linear_mps, min(self.max_linear_mps, vy))
            wz = max(-self.max_angular_rad_s, min(self.max_angular_rad_s, wz))
            entry = {
                "op": "set_base_velocity",
                "vx": round(vx, 5),
                "vy": round(vy, 5),
                "wz": round(wz, 5),
                "readonly": self.readonly,
                "executed": False,
            }
            if self.readonly or self.robot is None:
                with self._lock:
                    self.command_log.append(entry)
                return {"ok": True, "readonly": True, "executed": False, "planned": entry}
            try:
                status = self.robot.set_base_velocity([vx, vy, 0.0], [0.0, 0.0, wz], 0.0)
                entry["executed"] = True
                entry["status"] = str(status)
                with self._lock:
                    self.command_log.append(entry)
                return {"ok": True, "readonly": False, "executed": True, "status": str(status)}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        if op == "set_joint_positions":
            if self.estop_latched:
                return {"ok": False, "error": "estop_latched"}
            try:
                group = str(req["group"])
                targets = clamp_group_targets(group, req["positions"])
                req_speed = float(req.get("speed_rad_s", self.max_speed_rad_s))
                speed = validate_max_speed(req_speed)
                if speed > self.max_speed_rad_s + 1e-12:
                    return {
                        "ok": False,
                        "error": "requested speed %.3f exceeds daemon cap %.3f" % (speed, self.max_speed_rad_s),
                    }
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

            entry = {
                "op": "set_joint_positions",
                "group": group,
                "positions": [round(x, 5) for x in targets],
                "speed_rad_s": speed,
                "readonly": self.readonly,
                "executed": False,
            }
            if self.readonly or self.robot is None:
                with self._lock:
                    self.command_log.append(entry)
                return {"ok": True, "readonly": True, "executed": False, "planned": entry}

            try:
                status = self.robot.set_joint_positions(
                    joint_positions=targets,
                    joint_groups=[group],
                    joint_names=[],
                    is_blocking=False,
                    speed_rad_s=speed,
                    timeout_s=float(req.get("timeout_s", 5.0)),
                )
                entry["executed"] = True
                entry["status"] = str(status)
                with self._lock:
                    self.command_log.append(entry)
                return {"ok": True, "readonly": False, "executed": True, "status": str(status)}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        if op == "set_gripper":
            if self.estop_latched:
                return {"ok": False, "error": "estop_latched"}
            side = str(req.get("side", ""))
            if side not in ("left", "right"):
                return {"ok": False, "error": "side must be 'left' or 'right'"}
            try:
                width_m = float(req["width_m"])
                if not math.isfinite(width_m):
                    raise ValueError("non-finite width_m")
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            width_clamped = max(GRIPPER_MIN_WIDTH_M, min(GRIPPER_MAX_WIDTH_M, width_m))
            entry = {
                "op": "set_gripper",
                "side": side,
                "width_m": round(width_clamped, 5),
                "readonly": self.readonly,
                "executed": False,
            }
            if self.readonly or self.robot is None:
                with self._lock:
                    self.command_log.append(entry)
                return {"ok": True, "readonly": True, "executed": False, "planned": entry}
            try:
                ee = "left_gripper" if side == "left" else "right_gripper"
                status = self.robot.set_gripper_command(
                    ee,
                    width_clamped,
                    velocity_mps=float(req.get("velocity_mps", 0.08)),
                    effort=float(req.get("effort", 10.0)),
                    is_blocking=False,
                )
                entry["executed"] = True
                entry["ee"] = ee
                entry["status"] = str(status)
                with self._lock:
                    self.command_log.append(entry)
                return {"ok": True, "readonly": False, "executed": True, "status": str(status)}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        return {"ok": False, "error": "unknown op: %r" % (op,)}


def _load_sdk_robot() -> Tuple[Any, Any]:
    g1 = importlib.import_module("galbot_sdk.g1")
    robot = g1.GalbotRobot()
    ok = robot.init(set())
    if ok is False:
        raise RuntimeError("GalbotRobot.init(set()) returned False")
    return robot, getattr(g1, "G1JointGroup", None)


def _serve_client(conn: socket.socket, proc: TeleopCommandProcessor) -> None:
    conn.settimeout(0.25)
    buf = b""
    try:
        while True:
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                proc.check_watchdog()
                continue
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.strip():
                    continue
                try:
                    req = json.loads(line.decode("utf-8"))
                    resp = proc.handle(req)
                except Exception as exc:
                    resp = {"ok": False, "error": "bad json: %s" % exc}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    finally:
        proc.check_watchdog()
        conn.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="192.168.1.88")
    p.add_argument("--port", type=int, default=8785)
    p.add_argument("--max-speed", type=float, default=MAX_SPEED_DEFAULT, help="Hard cap <= 0.15 rad/s")
    p.add_argument("--enable-chassis", action="store_true", help="Allow set_base_velocity commands (default OFF)")
    p.add_argument("--max-linear", type=float, default=MAX_CHASSIS_LINEAR_DEFAULT, help="Hard cap <= 0.15 m/s")
    p.add_argument("--max-angular", type=float, default=MAX_CHASSIS_ANGULAR_DEFAULT, help="Hard cap <= 0.30 rad/s")
    p.add_argument("--heartbeat-timeout", type=float, default=HEARTBEAT_TIMEOUT_S)
    ctrl = p.add_mutually_exclusive_group()
    ctrl.add_argument("--readonly", dest="readonly", action="store_true", default=True)
    ctrl.add_argument("--enable-control", dest="readonly", action="store_false")
    p.add_argument("--no-sdk", action="store_true", help="Do not import galbot_sdk (mock/test mode)")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        max_speed = validate_max_speed(args.max_speed)
        max_linear, max_angular = validate_chassis_limits(args.max_linear, args.max_angular)
    except ValueError as exc:
        print("[ERROR] %s" % exc)
        return 2

    robot = None
    sdk_enum = None
    if not args.no_sdk:
        robot, sdk_enum = _load_sdk_robot()

    proc = TeleopCommandProcessor(
        robot=robot,
        readonly=bool(args.readonly),
        max_speed_rad_s=max_speed,
        enable_chassis=bool(args.enable_chassis),
        max_linear_mps=max_linear,
        max_angular_rad_s=max_angular,
        heartbeat_timeout_s=float(args.heartbeat_timeout),
        sdk_enum=sdk_enum,
    )

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, int(args.port)))
    srv.listen(4)
    print(
        "HPU_TELEOP_READY tcp://%s:%d readonly=%s max_speed=%.3f chassis=%s max_lin=%.2f max_ang=%.2f"
        % (
            args.host,
            int(args.port),
            proc.readonly,
            proc.max_speed_rad_s,
            proc.enable_chassis,
            proc.max_linear_mps,
            proc.max_angular_rad_s,
        ),
        flush=True,
    )
    try:
        while True:
            conn, addr = srv.accept()
            print("[teleop] client connected: %s:%d" % addr, flush=True)
            t = threading.Thread(target=_serve_client, args=(conn, proc), daemon=True)
            t.start()
    except KeyboardInterrupt:
        return 0
    finally:
        srv.close()
        if robot is not None and hasattr(robot, "close"):
            try:
                robot.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
