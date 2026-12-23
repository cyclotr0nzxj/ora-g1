#!/usr/bin/env python3
"""Phase 3a read-only real Galbot G1 connectivity, vision, FK, and dry-run action check."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ORA_ROOT = _REPO_ROOT / "Ora"
for _p in (str(_REPO_ROOT), str(_ORA_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from g1_ora.adapters.galbot_g1 import GalbotG1RealStation  # noqa: E402
from g1_ora.config.loader import load_station_config  # noqa: E402
from g1_ora.hpu_bridge.backend import MockG1Backend  # noqa: E402
from g1_ora.hpu_bridge.bridge_server import start_bridge_in_thread  # noqa: E402
from g1_ora.kinematics.frame_align import rotmat_to_rot6d  # noqa: E402


def _make_dry_run_chunk(delta_p_left: tuple[float, float, float], grip_left: float, horizon: int = 5) -> np.ndarray:
    """Build a smooth (H, 20) REL_EEF_ROT6D ramp moving only the left arm."""
    eye6 = rotmat_to_rot6d(np.eye(3, dtype=np.float64)).astype(np.float32)
    chunk = np.zeros((horizon, 20), dtype=np.float32)
    dp = np.asarray(delta_p_left, dtype=np.float64)
    for k in range(horizon):
        frac = float(k + 1) / float(horizon)
        chunk[k, 0:3] = (dp * frac).astype(np.float32)
        chunk[k, 3:9] = eye6
        chunk[k, 9] = np.float32(grip_left * frac)
        chunk[k, 13:19] = eye6
    return chunk


def _check_wbc_hold(station: GalbotG1RealStation, capture: dict[str, Any]) -> dict[str, Any]:
    """Check the SDK -> Ora -> WBC round trip, before any interpolation or hardware writes."""
    initial = np.asarray(capture["metrics"]["capture_wbc_mount_xyzw"])
    actions = _make_dry_run_chunk((0., 0., 0.), 0.)
    actions[:, [9, 19]] = capture["state"][[9, 19]]
    result = station.submit(actions, speed=0.25).done.result(timeout=10)["last_dry_run"]
    targets = np.stack([result["wbc_mount_left_xyzw"], result["wbc_mount_right_xyzw"]], axis=1)
    drift = np.linalg.norm(targets[:, :, :3] - initial[:, :3], axis=2)
    dots = np.sum(targets[:, :, 3:] * initial[:, 3:], axis=2)
    angles = 2 * np.arccos(np.clip(np.abs(dots), 0., 1.))
    report = {"max_translation_mm": float(drift.max() * 1000),
              "max_rotation_deg": float(np.rad2deg(angles.max())),
              "guardrail_warnings": result["guardrail_warnings"]}
    print(f"[phase3a] Track 1 zero motion {report}", flush=True)
    # Numerical tolerance for the float32 state, independent of physical tracking error.
    if not (drift.max() < 1e-6 and angles.max() < 1e-6) or result["guardrail_warnings"]:
        raise RuntimeError("Track 1 zero-motion targets differ from the SDK capture")
    return report


def _save_rgb_png(rgb: np.ndarray, path: Path) -> None:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"Failed to write image: {path}")


def _save_grid_png(top_rgb: np.ndarray, left_rgb: np.ndarray, right_rgb: np.ndarray, path: Path) -> None:
    h_top, w_top = top_rgb.shape[:2]
    wrists = np.concatenate([left_rgb, right_rgb], axis=1)
    if wrists.shape[1] != w_top:
        new_h = max(1, int(round(wrists.shape[0] * (float(w_top) / float(wrists.shape[1])))))
        wrists = cv2.resize(wrists, (w_top, new_h), interpolation=cv2.INTER_AREA)
    grid = np.concatenate([top_rgb, wrists], axis=0)
    _save_rgb_png(grid, path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hpu-url", default=None, help="HPU bridge URL (e.g. tcp://192.168.1.88:8780)")
    p.add_argument("--config", default=None, help="Path to g1_station.json")
    p.add_argument("--track", choices=("track1", "track2"), help="Read-only adapter path (default: station config)")
    p.add_argument("--save-dir", default=None, help="Directory to save rectified PNGs and info.json")
    p.add_argument("--duration-s", type=float, default=1.0, help="Seconds to sample camera FPS")
    p.add_argument(
        "--dry-run-action",
        action="store_true",
        default=True,
        help="Run read-only open-loop dry-run action sign checks (+Z lift, +Y left, gripper close)",
    )
    p.add_argument(
        "--no-dry-run-action",
        dest="dry_run_action",
        action="store_false",
        help="Skip dry-run action sign checks",
    )
    p.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Launch an in-process MockG1Backend loopback HPU bridge server",
    )
    p.add_argument(
        "--no-wbc-ready",
        action="store_true",
        default=False,
        help="With --mock, simulate DATA_COLLECTION_MODE (wbc_ready=False)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_station_config(args.config)
    hpu_url = args.hpu_url or cfg.hpu_url
    track = args.track or cfg.track

    mock_handle: Any = None
    mock_backend: MockG1Backend | None = None
    station: GalbotG1RealStation | None = None

    try:
        if args.mock:
            mock_backend = MockG1Backend(wbc_ready=not args.no_wbc_ready)
            mock_handle = start_bridge_in_thread(
                host="127.0.0.1",
                port=0,
                backend=mock_backend,
                readonly=True,
                track=track,
                config_path=args.config,
            )
            hpu_url = mock_handle.url
            print(f"[phase3a] Launched mock HPU bridge at {hpu_url} (wbc_ready={not args.no_wbc_ready})", flush=True)

        station = GalbotG1RealStation(
            config_path=args.config,
            hpu_url=hpu_url,
            track=track,
            readonly=True,
            view=False,
        )

        # Sample camera FPS for requested duration.
        wait_s = max(0.2, float(args.duration_s))
        time.sleep(wait_s)
        fps_raw = station.client.camera_fps()
        fps_list = (
            [round(float(fps_raw.get(k, 0.0)), 2) for k in ("top", "left_wrist", "right_wrist")]
            if isinstance(fps_raw, dict)
            else [round(float(x), 2) for x in fps_raw]
        )
        cap = station.capture()
        images = cap["images"]
        p_l = cap["state"][:3] - station.delta_t
        p_r = cap["state"][10:13] - station.delta_t
        z_table = float(cfg.z_table_g1)

        info: dict[str, Any] = {
            "hpu_url": hpu_url,
            "track": track,
            "connected": bool(station.client.connected),
            "station_readonly": bool(station.readonly),
            "hpu_readonly": bool(station.hpu_readonly),
            "wbc_ready": bool(station.wbc_ready),
            "camera_fps": fps_list,
            "image_shapes": [list(im.shape) for im in images],
            "calibration_warnings": list(station.calibration_warnings),
            "left_grasp_pose_base_m": [round(float(v), 4) for v in p_l],
            "right_grasp_pose_base_m": [round(float(v), 4) for v in p_r],
            "left_z_above_table_m": round(float(p_l[2] - z_table), 4),
            "right_z_above_table_m": round(float(p_r[2] - z_table), 4),
            "z_table_g1_m": z_table,
            "dry_run_checks": {},
        }

        print(f"[phase3a] HPU connected={info['connected']} url={hpu_url}", flush=True)
        print(
            f"[phase3a] readonly(station={info['station_readonly']}, hpu={info['hpu_readonly']}) "
            f"wbc_ready={info['wbc_ready']} (Track 1 {'AVAILABLE' if info['wbc_ready'] else 'UNAVAILABLE'})",
            flush=True,
        )
        print(f"[phase3a] 3-cam FPS={info['camera_fps']} shapes={info['image_shapes']}", flush=True)
        print(
            f"[phase3a] Left grasp base={info['left_grasp_pose_base_m']} (z-z_table={info['left_z_above_table_m']:+.4f} m) | "
            f"Right grasp base={info['right_grasp_pose_base_m']} (z-z_table={info['right_z_above_table_m']:+.4f} m)",
            flush=True,
        )
        if station.calibration_warnings:
            for warn in station.calibration_warnings:
                print(f"[phase3a] CALIB_WARNING: {warn}", flush=True)

        if args.dry_run_action:
            if track == "track1":
                info["dry_run_checks"]["zero_motion"] = _check_wbc_hold(station, cap)
            checks = [
                ("lift_plus_z", (0.0, 0.0, 0.03), 0.0),
                ("move_plus_y_left", (0.0, 0.03, 0.0), 0.0),
                ("close_left_gripper", (0.0, 0.0, 0.0), 1.0),
            ]
            for label, dp, grip in checks:
                chunk = _make_dry_run_chunk(dp, grip, horizon=5)
                job = station.submit(chunk, speed=1.0, lookahead=False)
                job.done.result(timeout=10.0)
                dr = dict(station.last_dry_run or {})
                info["dry_run_checks"][label] = {
                    "delta_p_left": [round(float(v), 5) for v in dr.get("delta_p_left", [])],
                    "ik_delta_q_left": [round(float(v), 5) for v in dr.get("ik_delta_q_left", [])],
                    "wbc_mount_left_xyzw": [round(float(v), 5) for v in dr.get("wbc_mount_left_last_xyzw", [])],
                    "gripper_left_sdk_m": round(float(dr.get("gripper_left_sdk_m", 0.0)), 5),
                    "guardrail_warnings": list(dr.get("guardrail_warnings", [])),
                }
                c = info["dry_run_checks"][label]
                print(
                    f"[phase3a] dry-run {label}: dp_L={c['delta_p_left']} "
                    f"dq_L={c['ik_delta_q_left']} "
                    f"wbc_mount_L_xyzw={c['wbc_mount_left_xyzw']} "
                    f"grip_L_sdk={c['gripper_left_sdk_m']} m "
                    f"warnings={c['guardrail_warnings']}",
                    flush=True,
                )

        if mock_backend is not None:
            writes = list(getattr(mock_backend, "command_log", []))
            info["mock_write_commands"] = len(writes)
            print(f"[phase3a] mock backend write command count: {len(writes)} (expected 0)", flush=True)

        if args.save_dir:
            out_dir = Path(args.save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            _save_rgb_png(images[0], out_dir / "top.png")
            _save_rgb_png(images[1], out_dir / "left_wrist.png")
            _save_rgb_png(images[2], out_dir / "right_wrist.png")
            _save_grid_png(images[0], images[1], images[2], out_dir / "grid.png")
            (out_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
            print(f"[phase3a] Saved top.png, left_wrist.png, right_wrist.png, grid.png, info.json -> {out_dir}", flush=True)

        return 0
    finally:
        if station is not None:
            station.close()
        if mock_handle is not None:
            mock_handle.stop()


if __name__ == "__main__":
    raise SystemExit(main())
