#!/usr/bin/env python3
"""Strictly read-only real Galbot G1 station calibration & scene-setup CLI.

Modes:
  status           Print live leg/head/torso/EE/fingertip heights vs g1_station.json.
  capture-pose     Sample settled live leg_q & head_q (and optional open home q16).
  capture-wbc-home Preview the settled SDK mount poses. With --write, confirm before saving.
  probe-table      Measure z_table_g1 from tape height (--table-height-m) or fingertip touch (--arm).
  sweep-head-view  Rectify a live head fisheye frame across tilt angles and save a 2x2 grid.

Safety: NEVER sends any motion or write RPC (only ``get_info`` and passive telemetry reads).
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ORA_ROOT = _REPO_ROOT / "Ora"
for _p in (str(_REPO_ROOT), str(_ORA_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from g1_ora.config.loader import DEFAULT_CONFIG_PATH, StationConfig, load_station_config  # noqa: E402
from g1_ora.hpu_bridge.protocol import HpuBridgeClient  # noqa: E402
from g1_ora.kinematics.frame_align import sdk_width_to_ora_grip, wbc_mount_poses, wbc_pose_error  # noqa: E402
from g1_ora.kinematics.ik_7dof import G1ArmIK7DoF  # noqa: E402
from g1_ora.sim.scene import set_pose_and_sync_state  # noqa: E402
from g1_ora.vision.camera_align import G1CameraPipeline, build_head_rectify_maps, rectify_coverage_ratio  # noqa: E402

POSE_STD_LIMIT_RAD = 0.005
PROBE_STD_LIMIT_M = 0.003


def _telemetry_to_q16(pkt: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray(pkt["left_arm"], dtype=np.float64).reshape(7)
    right = np.asarray(pkt["right_arm"], dtype=np.float64).reshape(7)
    widths_raw = pkt.get("gripper_widths_m") or [0.085, 0.085]
    widths = np.asarray([float(widths_raw[0]), float(widths_raw[1])], dtype=np.float64)
    q16 = np.empty(16, dtype=np.float64)
    q16[0:7] = left
    q16[7] = sdk_width_to_ora_grip(float(widths[0]))
    q16[8:15] = right
    q16[15] = sdk_width_to_ora_grip(float(widths[1]))
    return q16, widths


def compute_finger_tip_min_z(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm: str,
) -> tuple[float, np.ndarray]:
    """Return lowest world-frame Z and XYZ point across the arm's gripper finger collision geoms."""
    if arm not in ("left", "right"):
        raise ValueError(f"Expected arm 'left' or 'right', got {arm!r}")
    prefix = f"{arm}_gripper_"
    found = False
    best_z = math.inf
    best_xyz = np.zeros(3, dtype=np.float64)

    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if prefix not in gname or "finger" not in gname or "collision" not in gname:
            continue
        found = True
        R = data.geom_xmat[gid].reshape(3, 3)
        pos = data.geom_xpos[gid]
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[gid] >= 0:
            mesh_id = int(model.geom_dataid[gid])
            adr = int(model.mesh_vertadr[mesh_id])
            num = int(model.mesh_vertnum[mesh_id])
            if num > 0:
                verts_local = np.asarray(model.mesh_vert[adr : adr + num], dtype=np.float64)
                verts_world = verts_local @ R.T + pos
                idx = int(np.argmin(verts_world[:, 2]))
                cand_z = float(verts_world[idx, 2])
                if cand_z < best_z:
                    best_z = cand_z
                    best_xyz = verts_world[idx].copy()
                continue
        size = np.asarray(model.geom_size[gid], dtype=np.float64)
        cand_z = float(pos[2] - np.sum(np.abs(R[2, :]) * size))
        if cand_z < best_z:
            best_z = cand_z
            best_xyz = np.array([pos[0], pos[1], cand_z], dtype=np.float64)

    if not found:
        raise RuntimeError(f"No finger collision geoms found for {arm!r} gripper in G1 MJCF")
    return float(best_z), best_xyz


def sample_live_pose(
    client: HpuBridgeClient,
    samples: int = 15,
    timeout_s: float = 5.0,
    *,
    capture_wbc: bool = False,
) -> dict[str, Any]:
    """Collect ``samples`` distinct state packets (falling back to frames) without writing."""
    target = max(1, int(samples))
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    leg_list: list[np.ndarray] = []
    head_list: list[np.ndarray] = []
    q16_list: list[np.ndarray] = []
    width_list: list[np.ndarray] = []
    mounts: list[np.ndarray] = []
    last_feedback = None
    last_marker: tuple[str, Any] | None = None

    while len(leg_list) < target and time.monotonic() < deadline:
        pkt = client.latest_state()
        if pkt is None:
            pkt = client.latest_frame()
        if pkt is None:
            time.sleep(0.01)
            continue
        if not pkt.get("left_arm") or not pkt.get("right_arm") or not pkt.get("leg_q") or not pkt.get("head_q"):
            time.sleep(0.01)
            continue
        marker = (str(pkt.get("op", "state")), pkt.get("seq"), pkt.get("recv_ts"))
        if marker == last_marker:
            time.sleep(0.005)
            continue
        last_marker = marker
        if capture_wbc:
            if pkt.get("faults") or pkt.get("held"):
                raise RuntimeError("Cannot record Track 1 Home while the bridge is held or faulted")
            stamp = pkt.get("feedback_ts")
            if stamp is None or not math.isfinite(stamp) or (last_feedback is not None and stamp <= last_feedback):
                continue
            mounts.append(wbc_mount_poses(pkt))
            last_feedback = stamp
        leg_q = np.asarray(pkt["leg_q"], dtype=np.float64).reshape(5)
        head_q = np.asarray(pkt["head_q"], dtype=np.float64).reshape(2)
        q16, widths = _telemetry_to_q16(pkt)
        leg_list.append(leg_q)
        head_list.append(head_q)
        q16_list.append(q16)
        width_list.append(widths)
        if len(leg_list) < target:
            time.sleep(0.008)

    if not leg_list:
        raise TimeoutError(f"No live telemetry received from HPU bridge within {timeout_s:.1f}s")

    leg_arr = np.stack(leg_list, axis=0)
    head_arr = np.stack(head_list, axis=0)
    q16_arr = np.stack(q16_list, axis=0)
    width_arr = np.stack(width_list, axis=0)
    arm_indices = list(range(0, 7)) + list(range(8, 15))

    return {
        "count": int(leg_arr.shape[0]),
        "leg_q": np.mean(leg_arr, axis=0),
        "leg_std_max": float(np.max(np.std(leg_arr, axis=0))) if len(leg_arr) > 1 else 0.0,
        "head_q": np.mean(head_arr, axis=0),
        "head_std_max": float(np.max(np.std(head_arr, axis=0))) if len(head_arr) > 1 else 0.0,
        "q16": np.mean(q16_arr, axis=0),
        "q16_samples": q16_arr,
        "leg_samples": leg_arr,
        "head_samples": head_arr,
        "arm_std_max": float(np.max(np.std(q16_arr[:, arm_indices], axis=0))) if len(q16_arr) > 1 else 0.0,
        "gripper_widths_m": np.mean(width_arr, axis=0),
        "wbc_samples": mounts,
    }


def evaluate_kinematics(
    leg_q: np.ndarray,
    head_q: np.ndarray,
    q16: np.ndarray,
) -> dict[str, Any]:
    """Compute torso, head, grasp-pad TCP, and lowest finger-tip world poses via MuJoCo FK."""
    leg_arr = np.asarray(leg_q, dtype=np.float64).reshape(5)
    head_arr = np.asarray(head_q, dtype=np.float64).reshape(2)
    q16_arr = np.asarray(q16, dtype=np.float64).reshape(16)

    kin = G1ArmIK7DoF(leg_q=leg_arr, head_q=head_arr)
    (p_l, _), (p_r, _) = kin.tcp_poses(q16_arr)
    # Sync full model including finger follower joints for accurate mesh vertex bounds.
    set_pose_and_sync_state(kin.full_model, kin.full_data, q16_arr, leg_q=leg_arr, head_q=head_arr)

    torso_bid = mujoco.mj_name2id(kin.full_model, mujoco.mjtObj.mjOBJ_BODY, "torso_base_link")
    head_bid = mujoco.mj_name2id(kin.full_model, mujoco.mjtObj.mjOBJ_BODY, "head_link2")
    torso_pos = kin.full_data.xpos[torso_bid].copy() if torso_bid >= 0 else np.zeros(3, dtype=np.float64)
    head_pos = kin.full_data.xpos[head_bid].copy() if head_bid >= 0 else np.zeros(3, dtype=np.float64)
    if head_bid >= 0:
        R_head = kin.full_data.xmat[head_bid].reshape(3, 3)
        head_pitch_down_deg = math.degrees(math.asin(float(np.clip(-R_head[2, 0], -1.0, 1.0))))
    else:
        head_pitch_down_deg = 0.0

    l_min_z, l_tip_xyz = compute_finger_tip_min_z(kin.full_model, kin.full_data, "left")
    r_min_z, r_tip_xyz = compute_finger_tip_min_z(kin.full_model, kin.full_data, "right")

    return {
        "torso_pos_m": torso_pos,
        "head_pos_m": head_pos,
        "head_pitch_down_deg": float(head_pitch_down_deg),
        "left_grasp_m": np.asarray(p_l, dtype=np.float64),
        "right_grasp_m": np.asarray(p_r, dtype=np.float64),
        "left_finger_min_z_m": float(l_min_z),
        "left_finger_tip_xyz_m": l_tip_xyz,
        "right_finger_min_z_m": float(r_min_z),
        "right_finger_tip_xyz_m": r_tip_xyz,
    }


def _round_list(arr: np.ndarray | list[float], ndigits: int = 4) -> list[float]:
    return [round(float(x), ndigits) for x in arr]


def _apply_nested_update(data: dict[str, Any], key: str, value: Any) -> None:
    if isinstance(value, dict) and isinstance(data.get(key), dict):
        for sk, sv in value.items():
            _apply_nested_update(data[key], sk, sv)
    else:
        data[key] = value


def update_station_config_json(config_path: Path, updates: dict[str, Any]) -> dict[str, Any]:
    """Atomically update keys in ``g1_station.json`` and validate via ``load_station_config``."""
    path = Path(config_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    for k, v in updates.items():
        _apply_nested_update(raw, k, v)
    text = json.dumps(raw, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False, suffix=".tmp") as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    try:
        load_station_config(tmp_path)
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return raw


def _fetch_info(client: HpuBridgeClient) -> dict[str, Any]:
    res = client.request("get_info", timeout_s=6.0)
    if isinstance(res, dict) and isinstance(res.get("info"), dict):
        return dict(res["info"])
    return dict(res) if isinstance(res, dict) else {}


def _calib_diff_summary(info: dict[str, Any], cfg: StationConfig) -> str:
    raw_cam = None
    for key in ("camera_calibration", "head_camera_calib", "head_camera"):
        if isinstance(info.get(key), dict):
            raw_cam = info[key]
            break
    if raw_cam is None and isinstance(info.get("cameras"), dict):
        raw_cam = info["cameras"].get("head") or info["cameras"].get("top")
    if not isinstance(raw_cam, dict):
        return "unavailable from HPU get_info"
    diffs: list[str] = []
    if "K" in raw_cam:
        try:
            k_live = np.asarray(raw_cam["K"], dtype=np.float64).reshape(3, 3)
            k_cfg = np.asarray(cfg.head_camera.K, dtype=np.float64).reshape(3, 3)
            diffs.append(f"K_max_abs={float(np.max(np.abs(k_live - k_cfg))):.4f}")
        except Exception:
            diffs.append("K=unparseable")
    if "D" in raw_cam:
        try:
            d_live = np.asarray(raw_cam["D"], dtype=np.float64).reshape(-1)[:4]
            d_cfg = np.asarray(cfg.head_camera.D, dtype=np.float64).reshape(-1)[:4]
            diffs.append(f"D_max_abs={float(np.max(np.abs(d_live - d_cfg))):.4f}")
        except Exception:
            diffs.append("D=unparseable")
    return ", ".join(diffs) if diffs else "present (no K/D fields)"


def _run_status(client: HpuBridgeClient, cfg: StationConfig, profile: str, samples: int) -> int:
    info = _fetch_info(client)
    pose = sample_live_pose(client, samples=samples)
    fk = evaluate_kinematics(pose["leg_q"], pose["head_q"], pose["q16"])
    z_table = float(cfg.z_table_g1)
    z_margin = float(cfg.guardrails.get("z_margin", 0.05))
    total_tilt = fk["head_pitch_down_deg"] + float(cfg.head_camera.tilt_down_deg)
    cfg_leg = cfg.leg_profiles.get(profile)
    cfg_head = list(cfg.head_q)

    print(f"=== G1 Live Calibration Status (profile={profile}, samples={pose['count']}) ===")
    print(f"readonly(hpu)={info.get('readonly', True)} wbc_ready={info.get('wbc_ready', False)} sn={info.get('serial_number', info.get('sn', '?'))}")
    print(f"leg_q   live = {_round_list(pose['leg_q'])}  (std_max={pose['leg_std_max']:.5f} rad)")
    if cfg_leg is not None:
        leg_diff = pose["leg_q"] - np.asarray(cfg_leg, dtype=np.float64)
        print(f"leg_q   cfg  = {_round_list(cfg_leg)}  (diff={_round_list(leg_diff)})")
    print(f"head_q  live = {_round_list(pose['head_q'])}  (std_max={pose['head_std_max']:.5f} rad)")
    print(f"head_q  cfg  = {_round_list(cfg_head)}  (diff={_round_list(pose['head_q'] - np.asarray(cfg_head))})")
    print(f"torso_pos_m  = {_round_list(fk['torso_pos_m'])}")
    print(f"head_pos_m   = {_round_list(fk['head_pos_m'])}  head_pitch_down={fk['head_pitch_down_deg']:.2f} deg")
    print(f"rectify cfg  = f_new={cfg.head_camera.f_new} tilt_down_deg={cfg.head_camera.tilt_down_deg} -> total_optical_tilt={total_tilt:.2f} deg")
    print(f"K/D diff     = {_calib_diff_summary(info, cfg)}")
    print(f"gripper_w_m  = {_round_list(pose['gripper_widths_m'])}  (ora_grip=[{pose['q16'][7]:.3f}, {pose['q16'][15]:.3f}])")
    print(
        f"left  grasp  = {_round_list(fk['left_grasp_m'])}  finger_min_z={fk['left_finger_min_z_m']:.4f} m "
        f"(above z_table: {fk['left_finger_min_z_m'] - z_table:+.4f} m)"
    )
    print(
        f"right grasp  = {_round_list(fk['right_grasp_m'])}  finger_min_z={fk['right_finger_min_z_m']:.4f} m "
        f"(above z_table: {fk['right_finger_min_z_m'] - z_table:+.4f} m)"
    )
    print(f"z_table_g1   = {z_table:.4f} m  (z_floor = {z_table + z_margin:.4f} m, z_margin = {z_margin:.4f} m)")
    return 0


def _run_capture_wbc_home(client: HpuBridgeClient, cfg: StationConfig, path: Path,
                          profile: str, samples: int, write: bool) -> int:
    if profile not in cfg.leg_profiles or samples < 2:
        raise ValueError("Track 1 Home requires a known leg profile and at least two samples")
    pose = sample_live_pose(client, samples=samples, capture_wbc=True)
    if pose["count"] != samples:
        raise TimeoutError("Insufficient distinct SDK samples for Track 1 Home")
    mounts = np.stack(pose["wbc_samples"])
    # Keep a single synchronized pair. Averaging q and -q can cancel a valid quaternion.
    target = mounts[-1]
    distance, angle = wbc_pose_error(mounts, target)
    if distance > 0.002 or angle > math.radians(1):
        raise RuntimeError("SDK mount poses are moving. Wait for both arms to settle")
    home = {
        "ee_frames": cfg.track1_wbc.ee_frames,
        "reference_frames": cfg.track1_wbc.reference_frames,
        "lee_pose": target[0].tolist(),
        "ree_pose": target[1].tolist(),
    }
    print(f"Track 1 Home [{profile}] {json.dumps(home, indent=2)}")
    if not write:
        print("[DRY-RUN] Use --write to confirm and save this profile")
        return 0
    if input(f"Confirm the displayed Home for {profile} in {path}. Type HOME to save: ").strip() != "HOME":
        print("Cancelled")
        return 1
    update_station_config_json(path, {"track1_wbc": {"home_profiles": {profile: home}}})
    print(f"[SAVED] Track 1 Home [{profile}] in {path}")
    return 0


def _run_capture_pose(
    client: HpuBridgeClient,
    cfg: StationConfig,
    config_path: Path,
    profile: str,
    samples: int,
    capture_home: bool,
    write: bool,
) -> int:
    pose = sample_live_pose(client, samples=samples)
    if pose["leg_std_max"] > POSE_STD_LIMIT_RAD or pose["head_std_max"] > POSE_STD_LIMIT_RAD:
        print(
            f"[ERROR] Robot not settled: leg_std_max={pose['leg_std_max']:.5f} rad, "
            f"head_std_max={pose['head_std_max']:.5f} rad (limit {POSE_STD_LIMIT_RAD:.5f} rad)",
            file=sys.stderr,
        )
        return 2
    if capture_home and pose["arm_std_max"] > POSE_STD_LIMIT_RAD:
        print(
            f"[ERROR] Arms not settled for --capture-home: arm_std_max={pose['arm_std_max']:.5f} rad "
            f"(limit {POSE_STD_LIMIT_RAD:.5f} rad)",
            file=sys.stderr,
        )
        return 2

    fk = evaluate_kinematics(pose["leg_q"], pose["head_q"], pose["q16"])
    updates: dict[str, Any] = {
        "leg_profile": profile,
        "leg_profiles": {profile: _round_list(pose["leg_q"])},
        "head_q": _round_list(pose["head_q"]),
    }
    home_q16 = pose["q16"].copy()
    home_q16[7] = 0.0
    home_q16[15] = 0.0
    if capture_home:
        updates["home_profiles"] = {profile: _round_list(home_q16)}

    print(f"=== Capture Pose (profile={profile}, samples={pose['count']}) ===")
    print(f"leg_q   = {updates['leg_profiles'][profile]}  (torso_z={fk['torso_pos_m'][2]:.4f} m)")
    print(f"head_q  = {updates['head_q']}  (head_pitch_down={fk['head_pitch_down_deg']:.2f} deg)")
    if capture_home:
        print(f"home_q  = {updates['home_profiles'][profile]} (grippers set to 0.0 open)")
    if write:
        update_station_config_json(config_path, updates)
        print(f"[SAVED] Updated {config_path}")
    else:
        print("[DRY-RUN] Pass --write to save into g1_station.json")
    return 0


def _run_probe_table(
    client: HpuBridgeClient,
    cfg: StationConfig,
    config_path: Path,
    samples: int,
    table_height_m: float | None,
    arm: str | None,
    write: bool,
) -> int:
    z_margin = float(cfg.guardrails.get("z_margin", 0.05))
    x_min = float(cfg.guardrails.get("workspace_x_min", 0.22))
    x_max = float(cfg.guardrails.get("workspace_x_max", 0.78))
    y_abs = float(cfg.guardrails.get("workspace_y_abs", 0.58))

    if table_height_m is not None:
        z_table = float(table_height_m)
        if not math.isfinite(z_table) or z_table <= 0.1 or z_table >= 1.5:
            print(f"[ERROR] Invalid --table-height-m {z_table} (expected 0.1 < h < 1.5)", file=sys.stderr)
            return 2
        method = "tape_measure"
        print(f"=== Probe Table ({method}) ===")
        print(f"z_table_g1 = {z_table:.4f} m")
    else:
        if arm not in ("left", "right", "both"):
            print("[ERROR] Specify either --table-height-m <m> or --arm left|right|both", file=sys.stderr)
            return 2
        pose = sample_live_pose(client, samples=samples)
        sides = ("left", "right") if arm == "both" else (arm,)
        zs: dict[str, list[float]] = {s: [] for s in sides}
        kin = G1ArmIK7DoF(leg_q=pose["leg_q"], head_q=pose["head_q"])
        for i in range(pose["count"]):
            set_pose_and_sync_state(
                kin.full_model,
                kin.full_data,
                pose["q16_samples"][i],
                leg_q=pose["leg_samples"][i],
                head_q=pose["head_samples"][i],
            )
            for s in sides:
                z_s, _ = compute_finger_tip_min_z(kin.full_model, kin.full_data, s)
                zs[s].append(z_s)
        all_z: list[float] = []
        print(f"=== Probe Table (touch arm={arm}, samples={pose['count']}) ===")
        for s in sides:
            arr = np.asarray(zs[s], dtype=np.float64)
            mean_z = float(np.mean(arr))
            std_z = float(np.std(arr)) if len(arr) > 1 else 0.0
            print(f"{s:5s} finger_tip_min_z = {mean_z:.4f} m (std={std_z:.5f} m)")
            if std_z > PROBE_STD_LIMIT_M:
                print(
                    f"[ERROR] {s} fingertip not steady: std={std_z:.5f} m > {PROBE_STD_LIMIT_M:.5f} m",
                    file=sys.stderr,
                )
                return 2
            all_z.append(mean_z)
        z_table = float(np.mean(all_z))
        if len(sides) == 2:
            print(f"left-right delta = {abs(all_z[0] - all_z[1]):.4f} m")
        print(f"z_table_g1 = {z_table:.4f} m (mean)")

    z_floor = z_table + z_margin
    print(f"safety z_floor = {z_floor:.4f} m (z_table + {z_margin:.4f} m margin)")
    print(f"workspace XY   = x:[{x_min:.2f}, {x_max:.2f}] m, y:[{-y_abs:.2f}, {+y_abs:.2f}] m")
    if write:
        update_station_config_json(config_path, {"z_table_g1": round(z_table, 4)})
        print(f"[SAVED] Updated z_table_g1={round(z_table, 4)} in {config_path}")
    else:
        print("[DRY-RUN] Pass --write to save z_table_g1 into g1_station.json")
    return 0


def _decode_top_rgb(frame: dict[str, Any]) -> np.ndarray:
    blobs = frame.get("blobs") or []
    if not blobs:
        raise RuntimeError("HPU frame contains no camera JPEG blobs")
    buf = np.frombuffer(blobs[0], dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode head camera JPEG blob")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _draw_crosshair_and_label(rgb: np.ndarray, label: str) -> np.ndarray:
    out = rgb.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.line(out, (cx - 24, cy), (cx + 24, cy), (0, 255, 128), 1, cv2.LINE_AA)
    cv2.line(out, (cx, cy - 24), (cx, cy + 24), (0, 255, 128), 1, cv2.LINE_AA)
    cv2.rectangle(out, (8, 8), (min(w - 8, 560), 42), (0, 0, 0), -1)
    cv2.putText(out, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _run_sweep_head_view(
    client: HpuBridgeClient,
    cfg: StationConfig,
    config_path: Path,
    tilts_str: str,
    f_new_override: float | None,
    save_dir: Path | None,
    set_head_tilt: float | None,
    write: bool,
) -> int:
    tilts = [float(x.strip()) for x in tilts_str.split(",") if x.strip()]
    if not tilts:
        print("[ERROR] --tilts must contain at least one angle", file=sys.stderr)
        return 2
    f_new = float(cfg.head_camera.f_new if f_new_override is None else f_new_override)
    out_size = (int(cfg.head_camera.out_width), int(cfg.head_camera.out_height))
    src_size = (int(cfg.head_camera.width), int(cfg.head_camera.height))
    K = np.asarray(cfg.head_camera.K, dtype=np.float64)
    D = np.asarray(cfg.head_camera.D, dtype=np.float64)

    frame = client.wait_for_frame(timeout_s=5.0)
    raw_rgb = _decode_top_rgb(frame)
    leg_q = np.asarray(frame["leg_q"], dtype=np.float64).reshape(5)
    head_q = np.asarray(frame["head_q"], dtype=np.float64).reshape(2)
    q16, _ = _telemetry_to_q16(frame)
    fk = evaluate_kinematics(leg_q, head_q, q16)
    head_pitch_deg = fk["head_pitch_down_deg"]

    tiles: list[np.ndarray] = []
    print(f"=== Head View Tilt Sweep (f_new={f_new:.2f}, head_pitch_down={head_pitch_deg:.2f} deg) ===")
    for tilt in tilts:
        map1, map2 = build_head_rectify_maps(K, D, f_new=f_new, tilt_down_deg=tilt, out_size=out_size)
        rect_rgb = cv2.remap(raw_rgb, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        cov = rectify_coverage_ratio(K, D, f_new=f_new, tilt_down_deg=tilt, src_size=src_size, out_size=out_size)
        valid_ratio = float(cov["valid_ratio"])
        total_deg = head_pitch_deg + tilt
        label = f"tilt={tilt:.1f}deg  total={total_deg:.1f}deg  valid={valid_ratio:.3f}"
        print(f"  {label}")
        tiles.append(_draw_crosshair_and_label(rect_rgb, label))

    cols = 2
    rows = int(math.ceil(len(tiles) / float(cols)))
    tile_h, tile_w = tiles[0].shape[:2]
    while len(tiles) < rows * cols:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    grid_rows = [np.concatenate(tiles[r * cols : (r + 1) * cols], axis=1) for r in range(rows)]
    grid_rgb = np.concatenate(grid_rows, axis=0)

    out_dir = Path(save_dir) if save_dir is not None else (_REPO_ROOT / "phase3a_calib")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "head_view_sweep.png"
    if not cv2.imwrite(str(out_path), cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Failed to write {out_path}")
    print(f"[SAVED] Sweep comparison image -> {out_path}")

    if set_head_tilt is not None:
        head_updates: dict[str, Any] = {"tilt_down_deg": float(set_head_tilt)}
        if f_new_override is not None:
            head_updates["f_new"] = float(f_new_override)
        if write:
            update_station_config_json(config_path, {"head_camera": head_updates})
            print(f"[SAVED] Updated head_camera={head_updates} in {config_path}")
        else:
            print(f"[DRY-RUN] Would update head_camera={head_updates}; pass --write to save")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--mode",
        default="status",
        choices=("status", "capture-pose", "capture-wbc-home", "probe-table", "sweep-head-view",
                 "validate-head-projection"),
        help="Calibration mode (all strictly read-only)",
    )
    p.add_argument("--hpu-url", default=None, help="HPU bridge TCP URL (default from g1_station.json)")
    p.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to g1_station.json")
    p.add_argument("--profile", default=None, help="Leg profile name to compare/update (default from config)")
    p.add_argument("--samples", type=int, default=15, help="Number of state packets to average")
    p.add_argument("--capture-home", action="store_true", help="In capture-pose, also save arms as open home_profiles[profile]")
    p.add_argument("--table-height-m", type=float, default=None, help="In probe-table, direct tape-measure height in meters")
    p.add_argument("--arm", choices=("left", "right", "both"), default=None, help="In probe-table, fingertip touch arm")
    p.add_argument("--tilts", default="20,25,30,35", help="In sweep-head-view, comma-separated tilt_down_deg values")
    p.add_argument("--f-new", type=float, default=None, help="In sweep-head-view, override rectified focal length")
    p.add_argument("--set-head-tilt", type=float, default=None, help="In sweep-head-view, persist chosen tilt_down_deg")
    p.add_argument("--save-dir", default=None, help="Directory to save head_view_sweep.png")
    p.add_argument("--landmarks-json", type=Path, help="Offline file with points_base, pixels, T_base_from_cam_opt")
    p.add_argument("--write", action="store_true", help="Persist updates into g1_station.json (default dry-run)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config)
    cfg = load_station_config(config_path)
    if args.mode == "validate-head-projection":
        if args.landmarks_json is None:
            raise ValueError("--landmarks-json is required")
        measurements = json.loads(args.landmarks_json.read_text())
        pipeline = G1CameraPipeline.from_config(cfg)
        calibration = pipeline.top.calib
        if "pixels_raw" in measurements:
            pixels = cv2.fisheye.undistortPoints(
                np.asarray(measurements["pixels_raw"], dtype=np.float64).reshape(-1, 1, 2),
                calibration.K, calibration.D, R=pipeline.top.R_rect, P=pipeline.top.K_new,
            ).reshape(-1, 2)
        else:
            pixels = measurements["pixels"]
        report = pipeline.validate_top_projection(
            measurements["points_base"], pixels, measurements["T_base_from_cam_opt"])
        print(json.dumps(report, indent=2))
        return 0
    profile = args.profile or cfg.leg_profile
    hpu_url = args.hpu_url or cfg.hpu_url

    client = HpuBridgeClient(hpu_url, timeout_s=5.0)
    try:
        client.wait_for_frame(timeout_s=6.0)
        if args.mode == "status":
            return _run_status(client, cfg, profile, args.samples)
        if args.mode == "capture-wbc-home":
            return _run_capture_wbc_home(client, cfg, config_path, profile, args.samples, args.write)
        if args.mode == "capture-pose":
            return _run_capture_pose(client, cfg, config_path, profile, args.samples, args.capture_home, args.write)
        if args.mode == "probe-table":
            return _run_probe_table(client, cfg, config_path, args.samples, args.table_height_m, args.arm, args.write)
        if args.mode == "sweep-head-view":
            save_dir = Path(args.save_dir) if args.save_dir else None
            return _run_sweep_head_view(
                client, cfg, config_path, args.tilts, args.f_new, save_dir, args.set_head_tilt, args.write
            )
        raise ValueError(f"Unsupported mode: {args.mode}")
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
