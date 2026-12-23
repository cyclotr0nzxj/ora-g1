"""End-to-end tests for GalbotG1RealStation (readonly, Track 2, Track 1 WBC, and phase3a_check)."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import msgpack
import numpy as np
import pytest
import websockets

from g1_ora.adapters.galbot_g1 import (
    GalbotG1RealStation,
    pose_to_mount_xyzw,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
    slerp_xyzw,
)
from g1_ora.adapters.registry import ADAPTERS, load_adapter
from g1_ora.hpu_bridge.backend import MockG1Backend
from g1_ora.hpu_bridge.bridge_server import start_bridge_in_thread
from g1_ora.kinematics.frame_align import (
    decode_action_row,
    grasp_pose_to_mount_pose,
    ora_grip_to_sdk_width,
    rotmat_to_rot6d,
)
from ora.playground.station_server import StationServer

REPO_ROOT = Path(__file__).resolve().parents[1]
ORA_ROOT = REPO_ROOT / "Ora"
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
STATION_SCRIPT = REPO_ROOT / "scripts" / "run_g1_station.py"
PHASE3A_SCRIPT = REPO_ROOT / "scripts" / "phase3a_check.py"


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _nd(a: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(a)
    return {
        "__ndarray__": True,
        "data": a.tobytes(),
        "dtype": a.dtype.str,
        "shape": list(a.shape),
    }


def _from_nd(m: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(m["data"], dtype=np.dtype(m["dtype"])).reshape(m["shape"])


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _make_left_only_chunk(
    dp_left: tuple[float, float, float],
    drot_left: np.ndarray | None = None,
    grip_left: float = 0.0,
    horizon: int = 5,
) -> np.ndarray:
    eye6 = rotmat_to_rot6d(np.eye(3, dtype=np.float64)).astype(np.float32)
    chunk = np.zeros((horizon, 20), dtype=np.float32)
    dp = np.asarray(dp_left, dtype=np.float64)
    for k in range(horizon):
        frac = float(k + 1) / float(horizon)
        chunk[k, 0:3] = (dp * frac).astype(np.float32)
        if drot_left is not None:
            q_end = rotmat_to_quat_xyzw(drot_left)
            q_k = slerp_xyzw([0.0, 0.0, 0.0, 1.0], q_end, frac)
            chunk[k, 3:9] = rotmat_to_rot6d(quat_xyzw_to_rotmat(q_k)).astype(np.float32)
        else:
            chunk[k, 3:9] = eye6
        chunk[k, 9] = np.float32(grip_left * frac)
        chunk[k, 13:19] = eye6
    return chunk


async def _recv_reply(ws, req_id: int, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Timed out waiting for reply id={req_id}")
        raw = await asyncio.wait_for(ws.recv(), timeout=rem)
        msg = msgpack.unpackb(raw)
        if msg.get("type") == "reply" and msg.get("id") == req_id:
            return msg


async def _recv_type(ws, msg_type: str, timeout: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Timed out waiting for message type={msg_type}")
        raw = await asyncio.wait_for(ws.recv(), timeout=rem)
        msg = msgpack.unpackb(raw)
        if msg.get("type") == msg_type:
            return msg


def test_registry_and_cli_flags() -> None:
    assert "galbot_g1" in ADAPTERS
    assert ADAPTERS["galbot_g1"] == "g1_ora.adapters.galbot_g1:make"
    assert "galbot_g1_sim" in ADAPTERS

    spec = importlib.util.spec_from_file_location("run_g1_station_p3", STATION_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Phase 2 defaults remain intact + real defaults to readonly=True.
    defaults = mod.parse_args([])
    assert defaults.adapter == "galbot_g1_sim"
    assert defaults.sim_clock == "lockstep"
    assert defaults.leg_profile == "raised"
    assert defaults.wrist_tilt_deg == 0.0
    assert defaults.readonly is True
    assert defaults.track == "track2"
    assert defaults.batch is False
    assert defaults.guardrail_mode == "dry_run"

    args = mod.parse_args(
        [
            "--adapter",
            "galbot_g1",
            "--hpu-url",
            "tcp://127.0.0.1:8780",
            "--enable-control",
            "--track",
            "track1",
            "--batch",
            "--head-tilt-deg",
            "30.0",
            "--head-f-new",
            "650.0",
            "--left-wrist-rot",
            "90",
            "--right-wrist-rot",
            "270",
            "--guardrail-mode",
            "tabletop",
        ]
    )
    assert args.adapter == "galbot_g1"
    assert args.readonly is False
    assert args.track == "track1"
    assert args.batch is True
    assert args.head_tilt_deg == 30.0
    assert args.head_f_new == 650.0
    assert args.left_wrist_rot == 90
    assert args.right_wrist_rot == 270
    assert args.guardrail_mode == "tabletop"


def test_quat_xyzw_and_slerp_roundtrip() -> None:
    rng = np.random.default_rng(123)
    mats = [
        np.eye(3, dtype=np.float64),
        _rot_x(np.pi / 2),
        _rot_y(np.pi / 2),
        _rot_z(np.pi / 2),
        _rot_x(np.pi),
        _rot_y(np.pi),
        _rot_z(np.pi),
    ]
    for _ in range(16):
        ax, ay, az = rng.uniform(-np.pi, np.pi, size=3)
        mats.append(_rot_z(az) @ _rot_y(ay) @ _rot_x(ax))

    for r in mats:
        q = rotmat_to_quat_xyzw(r)
        assert q.shape == (4,)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-12
        assert q[3] >= 0.0
        r_rt = quat_xyzw_to_rotmat(q)
        np.testing.assert_allclose(r_rt, r, atol=1e-10)

    # Verify explicit axis-angle xyzw convention: +90 deg around Z -> [0, 0, sin(45), cos(45)].
    q_z90 = rotmat_to_quat_xyzw(_rot_z(np.pi / 2))
    np.testing.assert_allclose(q_z90, [0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-12)

    # Shortest-arc SLERP invariance to antipodal sign flip (-q1).
    q0 = rotmat_to_quat_xyzw(_rot_y(0.3))
    q1 = rotmat_to_quat_xyzw(_rot_y(1.1) @ _rot_z(-0.5))
    mid_pos = slerp_xyzw(q0, q1, 0.5)
    mid_neg = slerp_xyzw(q0, -q1, 0.5)
    assert abs(float(np.dot(mid_pos, mid_neg))) > 1.0 - 1e-12


def test_readonly_station_server_ws_and_calib_warning() -> None:
    backend = MockG1Backend(wbc_ready=True)
    # Inject leg offset > 0.02 rad before connecting to verify calibration warning & base sync.
    backend.inject_leg_drift(0.05, index=0)
    bridge = start_bridge_in_thread(host="127.0.0.1", port=0, backend=backend, readonly=True, track="track2")
    try:
        ns = argparse.Namespace(
            hpu_url=bridge.url,
            readonly=True,
            track="track2",
            batch=False,
            view=False,
            viser=False,
            view_port=None,
            guardrail_mode="dry_run",
            config=None,
            leg_profile="raised",
            head_tilt_deg=None,
            head_f_new=None,
            left_wrist_rot=None,
            right_wrist_rot=None,
            task="tabletop_pick_place",
            seed=0,
            preset="real",
        )
        adapter = load_adapter("galbot_g1", ns)
        assert isinstance(adapter, GalbotG1RealStation)
        try:
            assert len(adapter.calibration_warnings) >= 1
            assert abs(float(adapter.kin.leg_q[0]) - float(backend.get_state()["leg_q"][0])) < 1e-9

            ws_port = _free_tcp_port()

            async def _run_ws() -> None:
                physics = ThreadPoolExecutor(1, thread_name_prefix="test-phys")
                server = StationServer(adapter, preview_hz=10.0, preview_scale=1.0, physics=physics)
                try:
                    async with websockets.serve(server.handle, "127.0.0.1", ws_port, max_size=None, compression=None):
                        async with websockets.connect(f"ws://127.0.0.1:{ws_port}", max_size=None, compression=None) as ws:
                            hello = await _recv_type(ws, "station_hello")
                            assert hello["hardware_lease"] is True
                            assert hello["sim_clock"] == "realtime"
                            assert "hardware_status" in hello
                            assert "fault" in hello
                            assert [c["shape"] for c in hello["cameras"]] == [
                                [540, 960, 3],
                                [360, 640, 3],
                                [360, 640, 3],
                            ]

                            # Capture rectified RGB uint8 + 20D state
                            await ws.send(msgpack.packb({"type": "capture", "id": 1, "quality": 0}))
                            cap = await _recv_reply(ws, 1)
                            assert "error" not in cap, cap.get("error")
                            imgs = [_from_nd(im) for im in cap["images"]]
                            assert [im.shape for im in imgs] == [(540, 960, 3), (360, 640, 3), (360, 640, 3)]
                            assert all(im.dtype == np.uint8 for im in imgs)
                            state0 = _from_nd(cap["state"])
                            assert state0.shape == (20,) and state0.dtype == np.float32
                            assert np.all(np.isfinite(state0))

                            # Execute dry-run chunk (+Z lift, +Y left, gripper close)
                            chunk = _make_left_only_chunk((0.0, 0.02, 0.03), grip_left=1.0, horizon=5)
                            await ws.send(
                                msgpack.packb(
                                    {"type": "execute", "id": 2, "actions": _nd(chunk), "speed": 1.0}
                                )
                            )
                            ex = await _recv_reply(ws, 2)
                            assert "error" not in ex, ex.get("error")
                            assert ex["metrics"]["readonly_dry_run"] is True

                            # Verify dry-run diagnostics populated
                            dr = adapter.last_dry_run
                            assert dr is not None and dr["accepted"] is True
                            assert dr["delta_p_left"][1] > 0.015
                            assert dr["delta_p_left"][2] > 0.020
                            assert len(dr["ik_delta_q_left"]) == 7
                            assert len(dr["wbc_mount_left_last_xyzw"]) == 7
                            assert dr["gripper_left_sdk_m"] == pytest.approx(0.0, abs=1e-6)

                            # home / zero / reset never issue write RPCs in readonly mode
                            await ws.send(msgpack.packb({"type": "home", "id": 3}))
                            hm = await _recv_reply(ws, 3)
                            assert "error" not in hm
                            await ws.send(msgpack.packb({"type": "zero", "id": 4}))
                            zr = await _recv_reply(ws, 4)
                            assert "error" not in zr
                            await ws.send(msgpack.packb({"type": "reset", "id": 5, "seed": 3}))
                            rst = await _recv_reply(ws, 5)
                            assert "error" not in rst
                finally:
                    physics.shutdown(wait=True)

            asyncio.run(_run_ws())
            assert backend.command_log == [], f"Expected ZERO write commands in readonly, got {backend.command_log}"
        finally:
            adapter.close()
    finally:
        bridge.stop()


def test_enable_control_rejected_when_hpu_readonly() -> None:
    backend = MockG1Backend(wbc_ready=True)
    bridge = start_bridge_in_thread(host="127.0.0.1", port=0, backend=backend, readonly=True, track="track2")
    try:
        with pytest.raises(RuntimeError, match="readonly"):
            GalbotG1RealStation(hpu_url=bridge.url, readonly=False, track="track2", view=False)
    finally:
        bridge.stop()


def test_track2_streaming_and_batch_and_hold_resume(tmp_path: Path) -> None:
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig

    cfg_path = tmp_path / "mock_g1_station.json"
    cfg_path.write_text(json.dumps(asdict(StationConfig())), encoding="utf-8")

    # 1. Streaming cmd_joints + cmd_gripper + hold/fault/resume
    backend = MockG1Backend(wbc_ready=True)
    bridge = start_bridge_in_thread(host="127.0.0.1", port=0, backend=backend, readonly=False, track="track2")
    try:
        st = GalbotG1RealStation(config_path=cfg_path, hpu_url=bridge.url, readonly=False, track="track2", batch=False, view=False)
        try:
            st.capture()
            chunk = _make_left_only_chunk((0.0, 0.02, 0.02), grip_left=0.8, horizon=5)
            job = st.submit(chunk, speed=1.0)
            res = job.done.result(timeout=10.0)
            assert res["faults"] == 0
            time.sleep(0.08)

            ops = [e["op"] for e in backend.command_log]
            assert "set_joint_commands" in ops
            grip_cmds = [e for e in backend.command_log if e["op"] == "set_gripper_command" and e["ee"] == "left_gripper"]
            assert len(grip_cmds) >= 1
            expected_width = ora_grip_to_sdk_width(0.8)
            assert min(abs(e["width_m"] - expected_width) for e in grip_cmds) < 0.01

            # set_gravity(True) releases lease and holds hardware
            backend.clear_command_log()
            hw = st.set_gravity(True)
            assert hw["gravity"] is True
            assert st.lease is False
            assert any(e["op"] == "set_joint_commands" for e in backend.command_log)

            # Latch fault via unsafe huge chunk, then resume cleanly
            st.capture()
            bad = np.zeros((5, 20), dtype=np.float32)
            bad[:, 0] = 0.5  # > 3x max_tcp_step_m
            bad[:, 3:9] = rotmat_to_rot6d(np.eye(3))
            bad[:, 13:19] = rotmat_to_rot6d(np.eye(3))
            with pytest.raises(RuntimeError, match="guardrail"):
                st.submit(bad)
            assert st.fault_state()["held"] is True
            st_after = st.resume()
            assert st_after["held"] is False
        finally:
            st.close()
    finally:
        bridge.stop()

    # 2. batch=True sends cmd_joints_batch
    backend_b = MockG1Backend(wbc_ready=True)
    bridge_b = start_bridge_in_thread(host="127.0.0.1", port=0, backend=backend_b, readonly=False, track="track2")
    try:
        st_b = GalbotG1RealStation(config_path=cfg_path, hpu_url=bridge_b.url, readonly=False, track="track2", batch=True, view=False)
        try:
            st_b.capture()
            chunk_b = _make_left_only_chunk((0.0, 0.015, 0.015), grip_left=0.5, horizon=5)
            job_b = st_b.submit(chunk_b, speed=1.0)
            job_b.done.result(timeout=10.0)
            time.sleep(0.08)
            batch_cmds = [e for e in backend_b.command_log if e["op"] == "set_joint_commands_batch"]
            assert len(batch_cmds) == 1
            assert len(batch_cmds[0]["points"]) == 5
            assert len(batch_cmds[0]["points"][0]) == 14
            assert len(batch_cmds[0]["times_from_start_s"]) == 5
        finally:
            st_b.close()
    finally:
        bridge_b.stop()


def test_track1_zero_motion_from_sdk_through_bridge() -> None:
    backend = MockG1Backend()
    # Reported mount XYZ, with simulated orientations (including the opposite
    # quaternion sign) and partially closed grippers. Joint FK intentionally differs.
    mounts = np.array([
        [0.30559, 0.32059, 1.06990, *rotmat_to_quat_xyzw(_rot_y(0.45))],
        [0.31330, -0.31046, 1.07127, *-rotmat_to_quat_xyzw(_rot_z(0.3) @ _rot_y(0.5))],
    ])
    backend._lee_pose, backend._ree_pose = mounts.tolist()
    backend._gripper_widths_m = [0.034, 0.051]
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1") as bridge:
        station = GalbotG1RealStation(hpu_url=bridge.url, readonly=False, track="track1", view=False)
        try:
            station.reset()
            cap = station.capture()
            np.testing.assert_allclose(cap["state"][[9, 19]], [0.6, 0.4], atol=1e-7)
            for start, mount in zip((0, 10), mounts):
                grasp = mount[:3] + quat_xyzw_to_rotmat(mount[3:]) @ [0.17246, 0., 0.]
                np.testing.assert_allclose(cap["state"][start:start+3], grasp + station.delta_t, atol=1e-7)

            actions = _make_left_only_chunk((0., 0., 0.))
            actions[:, [9, 19]] = cap["state"][[9, 19]]
            job = station.submit(actions, speed=0.25)
            job.done.result(timeout=5)
            assert not job.stationary.any()  # both arms really pass through the player
            commands = [entry["poses_xyzw"] for entry in backend.command_log
                        if entry["op"] == "set_end_effector_command"]
            assert len(commands) >= 5
            poses = np.asarray(commands)
            assert np.linalg.norm(poses[:, :, :3] - mounts[:, :3], axis=2).max() < 1e-6
            dots = np.sum(poses[:, :, 3:] * mounts[:, 3:], axis=2)
            np.testing.assert_allclose(np.abs(dots), 1., atol=1e-12, rtol=0.)
            np.testing.assert_allclose(backend.get_state()["gripper_widths_m"], [0.034, 0.051], atol=1e-8)
            assert not station.fault_state()["held"]
        finally:
            station.close()


def test_track1_uses_capture_packet_and_invalidates_bad_anchor() -> None:
    backend = MockG1Backend()
    with start_bridge_in_thread(backend=backend, readonly=True, track="track1") as bridge:
        station = GalbotG1RealStation(hpu_url=bridge.url, readonly=True, track="track1", view=False)
        try:
            with station.lock:
                snap = station._snapshot_locked()
            # Simulate a delayed observation whose WBC pose differs from latest_state.
            poses = dict(snap["frame"]["wbc_poses"])
            left = [0.30559, 0.32059, 1.06990, 0., 0., 0., 1.]
            poses["lee_pose"] = left
            snap["frame"] = dict(snap["frame"], wbc_poses=poses)
            cap = station.capture(snapshot=snap)
            np.testing.assert_allclose(cap["metrics"]["capture_wbc_mount_xyzw"][0], left)
            action = _make_left_only_chunk((0., 0., 0.01), horizon=1)
            dry = station.submit(action).done.result()["last_dry_run"]
            np.testing.assert_allclose(dry["wbc_mount_left_last_xyzw"], [*left[:2], left[2]+0.01, *left[3:]],
                                       atol=1e-7)
            assert dry["guardrail_warnings"] == []
            assert dry["ik_delta_q_left"] == []
            assert dry["elbow_check"] == "measured"
            for bad in ([], [0.] * 7, [np.nan, *left[1:]]):
                station.capture(snapshot=snap)
                broken = dict(snap, frame=dict(snap["frame"], wbc_poses=dict(poses, ree_pose=bad)))
                with pytest.raises(ValueError, match="WBC"):
                    station.capture(snapshot=broken)
                assert station.anchor20 is None
                assert station.submit(action).skipped
            assert not backend.command_log
        finally:
            station.close()


def test_track1_wbc_xyzw_streaming_and_drift_latch() -> None:
    # 1. Reject loudly when wbc_ready=False (DATA_COLLECTION_MODE vs WORKING_MODE)
    backend_off = MockG1Backend(wbc_ready=False)
    bridge_off = start_bridge_in_thread(host="127.0.0.1", port=0, backend=backend_off, readonly=False, track="track2")
    try:
        with pytest.raises(RuntimeError) as exc_info:
            GalbotG1RealStation(hpu_url=bridge_off.url, readonly=False, track="track1", view=False)
        msg = str(exc_info.value)
        assert "DATA_COLLECTION_MODE" in msg and "WORKING_MODE" in msg
    finally:
        bridge_off.stop()

    # 2. wbc_ready=True: stream exact mount_link xyzw poses + stationary right arm + drift latch
    backend = MockG1Backend(wbc_ready=True)
    bridge = start_bridge_in_thread(host="127.0.0.1", port=0, backend=backend, readonly=False, track="track1")
    try:
        st = GalbotG1RealStation(hpu_url=bridge.url, readonly=False, track="track1", view=False)
        try:
            cap = st.capture()
            anchor = cap["state"].astype(np.float64)
            init_right_wbc = list(backend.get_state()["wbc_poses"]["ree_pose"])

            drot = _rot_z(0.12)
            chunk = _make_left_only_chunk((0.0, 0.02, 0.02), drot_left=drot, grip_left=0.6, horizon=5)
            (p_l_goal, r_l_goal, _), _ = decode_action_row(chunk[-1], anchor, delta_t=st.kin.delta_t)
            p_mount_exp, r_mount_exp = grasp_pose_to_mount_pose(p_l_goal, r_l_goal)
            q_mount_exp = rotmat_to_quat_xyzw(r_mount_exp)
            pose_exp = pose_to_mount_xyzw(p_l_goal, r_l_goal)
            np.testing.assert_allclose(pose_exp[:3], p_mount_exp, atol=1e-12)
            np.testing.assert_allclose(pose_exp[3:7], q_mount_exp, atol=1e-12)

            job = st.submit(chunk, speed=1.0)
            res = job.done.result(timeout=10.0)
            assert res["faults"] == 0
            time.sleep(0.08)

            ee_cmds = [e for e in backend.command_log if e["op"] == "set_end_effector_command"]
            assert len(ee_cmds) >= 2
            last_cmd = ee_cmds[-1]
            assert last_cmd["ee_frames"] == ["left_arm_end_effector_mount_link", "right_arm_end_effector_mount_link"]
            assert last_cmd["reference_frames"] == ["world", "world"]

            left_last = np.asarray(last_cmd["poses_xyzw"][0], dtype=np.float64)
            right_last = np.asarray(last_cmd["poses_xyzw"][1], dtype=np.float64)
            np.testing.assert_allclose(left_last[:3], p_mount_exp, atol=2e-3)
            # Verify quaternion xyzw matches rotation matrix round-trip (up to double-cover sign).
            np.testing.assert_allclose(quat_xyzw_to_rotmat(left_last[3:7]), r_mount_exp, atol=1e-2)
            assert abs(float(np.linalg.norm(left_last[3:7])) - 1.0) < 1e-6
            # Stationary right arm stays locked at initial WBC pose.
            np.testing.assert_allclose(right_last[:3], init_right_wbc[:3], atol=1e-6)
            assert abs(float(np.dot(right_last[3:7], init_right_wbc[3:7]))) > 1.0 - 1e-6

            # Smooth shortest-arc interpolation: consecutive commands never jump > max_tcp_step_m + eps.
            for a, b in zip(ee_cmds[:-1], ee_cmds[1:]):
                step_l = float(np.linalg.norm(np.asarray(b["poses_xyzw"][0][:3]) - np.asarray(a["poses_xyzw"][0][:3])))
                assert step_l <= st.guardrails.config.max_tcp_step_m + 1e-3

            # Leg drift > 0.03 rad triggers clear_end_effector_command(hold=True) + latched fault!
            backend.clear_command_log()
            backend.inject_leg_drift(0.05, index=0)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                clears = [e for e in backend.command_log if e["op"] == "clear_end_effector_command" and e["hold"] is True]
                if clears and st.fault_state()["held"]:
                    break
                time.sleep(0.02)
            clears = [e for e in backend.command_log if e["op"] == "clear_end_effector_command" and e["hold"] is True]
            assert len(clears) >= 1, f"Expected clear_end_effector_command(hold=True), log={backend.command_log}"
            assert st.fault_state()["held"] is True

            # Reset torso/head and confirm resume clears the latched fault cleanly.
            backend.reset_torso_head()
            time.sleep(0.12)
            r_state = st.resume()
            assert r_state["held"] is False
        finally:
            st.close()
    finally:
        bridge.stop()


@pytest.mark.parametrize("track", ["track1", "track2"])
def test_phase3a_check_mock_cli(tmp_path: Path, track: str) -> None:
    out_dir = tmp_path / "phase3a_mock"
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["PYTHONPATH"] = f"{ORA_ROOT}:{REPO_ROOT}"
    proc = subprocess.run(
        [
            str(VENV_PYTHON),
            str(PHASE3A_SCRIPT),
            "--mock",
            "--track",
            track,
            "--duration-s",
            "0.4",
            "--save-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    for name, expected_shape in (
        ("top.png", (540, 960, 3)),
        ("left_wrist.png", (360, 640, 3)),
        ("right_wrist.png", (360, 640, 3)),
    ):
        p = out_dir / name
        assert p.is_file(), f"Missing {p}"
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        assert img is not None and img.shape == expected_shape
    assert (out_dir / "grid.png").is_file()
    info = json.loads((out_dir / "info.json").read_text(encoding="utf-8"))
    assert info["mock_write_commands"] == 0
    assert info["station_readonly"] is True
    assert info["hpu_readonly"] is True
    assert info["wbc_ready"] is True
    assert "lift_plus_z" in info["dry_run_checks"]
    if track == "track1":
        assert info["dry_run_checks"]["zero_motion"]["max_translation_mm"] < 0.001
        assert info["dry_run_checks"]["zero_motion"]["max_rotation_deg"] < 0.0001


def test_real_station_3d_mirror_has_no_sim_objects() -> None:
    import mujoco

    backend = MockG1Backend(wbc_ready=False)
    with start_bridge_in_thread(backend=backend, readonly=True, stream_hz=30.0, state_hz=60.0) as bridge:
        st = GalbotG1RealStation(hpu_url=bridge.url, readonly=True, view=True, settle_s=0.0)
        try:
            body_names = {
                mujoco.mj_id2name(st.view_model, mujoco.mjtObj.mjOBJ_BODY, i)
                for i in range(st.view_model.nbody)
            }
            for forbidden in ("red_block", "blue_block", "green_block", "target_tray", "play_table"):
                assert forbidden not in body_names, f"Unexpected sim body {forbidden!r} in real 3D mirror"
            assert "left_gripper_tcp_link" in body_names
            assert "right_gripper_tcp_link" in body_names
        finally:
            st.close()


def test_live_preview_station_server_streams_while_idle() -> None:
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    import msgpack
    import websockets

    from scripts.run_g1_station import LivePreviewStationServer

    async def _run() -> None:
        backend = MockG1Backend(wbc_ready=False)
        with start_bridge_in_thread(backend=backend, readonly=True, stream_hz=30.0, state_hz=60.0) as bridge:
            st = GalbotG1RealStation(hpu_url=bridge.url, readonly=True, view=False, settle_s=0.0)
            physics = ThreadPoolExecutor(1, thread_name_prefix="test-physics")
            server = LivePreviewStationServer(st, 10.0, 1.0, physics, None, idle_preview_hz=15.0)
            try:
                async with websockets.serve(server.handle, "127.0.0.1", 0, max_size=None, compression=None) as ws_srv:
                    port = ws_srv.sockets[0].getsockname()[1]
                    async with websockets.connect(f"ws://127.0.0.1:{port}", max_size=None, compression=None) as ws:
                        seen_hello = False
                        previews = []
                        deadline = asyncio.get_running_loop().time() + 3.0
                        while (not seen_hello or len(previews) < 2) and asyncio.get_running_loop().time() < deadline:
                            msg = msgpack.unpackb(await asyncio.wait_for(ws.recv(), timeout=2.0), raw=False)
                            if msg.get("type") == "station_hello":
                                seen_hello = True
                            elif msg.get("type") == "preview":
                                assert seen_hello, "preview arrived before station_hello"
                                previews.append(msg)
                        assert seen_hello
                        assert len(previews) >= 2
                        for p in previews:
                            assert len(p["images"]) == 3
                            assert all(isinstance(b, (bytes, bytearray)) and len(b) > 100 for b in p["images"])
                            q_field = p["q"]
                            if isinstance(q_field, dict) and q_field.get("__ndarray__"):
                                assert q_field["shape"] == [14]
                            else:
                                assert len(q_field) == 14
            finally:
                st.close()
                physics.shutdown(wait=True)
                server.view_pool.shutdown(wait=False)
                server.display_pool.shutdown(wait=False)
                server.preview_pool.shutdown(wait=False)
                server.view_jpeg_pool.shutdown(wait=False)
                server._idle_pool.shutdown(wait=False)

    asyncio.run(_run())


def test_intentional_gravity_hold_does_not_latch_false_fault() -> None:
    backend = MockG1Backend(wbc_ready=False)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track2", stream_hz=30.0, state_hz=60.0) as bridge:
        st = GalbotG1RealStation(hpu_url=bridge.url, readonly=False, track="track2", view=False, settle_s=0.5)
        try:
            st.settle()
            st.set_gravity(True)
            time.sleep(0.25)
            info_held = st.client.request("get_info")
            assert info_held["held"] is True
            assert info_held["faults"] == {}
            assert st.watchdog.held is False
            assert "hpu_bridge" not in st.watchdog.live

            st.set_gravity(False)
            time.sleep(0.15)
            info_resumed = st.client.request("get_info")
            assert info_resumed["held"] is False
            assert st.watchdog.held is False
            assert "hpu_bridge" not in st.watchdog.live
        finally:
            st.close()


def test_clamp_measured_lead_limits_pvt_lag_and_keeps_grippers() -> None:
    backend = MockG1Backend(wbc_ready=False)
    with start_bridge_in_thread(backend=backend, readonly=True, stream_hz=30.0, state_hz=60.0) as bridge:
        st = GalbotG1RealStation(hpu_url=bridge.url, readonly=True, view=False, settle_s=0.0)
        try:
            q_meas = st._home_q16.copy()
            q_target = q_meas + 0.30
            q_target[7] = 0.77
            q_target[15] = 0.42
            q_send = st._clamp_measured_lead(q_target, q_meas)
            max_lead = max(0.02, min(0.07, float(st.guardrails.config.max_joint_step_rad) * 0.9))
            assert np.all(np.abs(q_send[0:7] - q_meas[0:7]) <= max_lead + 1e-9)
            assert np.all(np.abs(q_send[8:15] - q_meas[8:15]) <= max_lead + 1e-9)
            assert abs(q_send[7] - 0.77) < 1e-9
            assert abs(q_send[15] - 0.42) < 1e-9
        finally:
            st.close()


def test_max_playback_speed_cap_and_fault_resync_resume(tmp_path: Path) -> None:
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig

    cfg_path = tmp_path / "mock_g1_station.json"
    cfg_path.write_text(json.dumps(asdict(StationConfig())), encoding="utf-8")

    backend = MockG1Backend(wbc_ready=False)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track2", stream_hz=30.0, state_hz=60.0) as bridge:
        st = GalbotG1RealStation(
            config_path=cfg_path,
            hpu_url=bridge.url,
            readonly=False,
            track="track2",
            view=False,
            max_playback_speed=0.25,
            settle_s=0.5,
        )
        try:
            st.capture()
            chunk = _make_left_only_chunk((0.0, 0.01, 0.01), grip_left=0.0, horizon=5)
            job = st.submit(chunk, speed=1.0)
            assert st.speed == 0.25
            job.done.result(timeout=10.0)
            # Every streamed cmd_joints uses time_from_start_s=0.0 (official VLA semantics)
            jc_cmds = [e for e in backend.command_log if e["op"] == "set_joint_commands"]
            assert jc_cmds and all(float(e.get("time_from_start_s", 0.0)) == 0.0 for e in jc_cmds)

            # Simulate stale _prev_cmd16 causing tracking_error fault -> resyncs to q_meas and resumes cleanly
            with st.lock:
                st._prev_cmd16 = st._q16_meas + 0.50
                st.watchdog.latch_fault("tracking_error", "tracking error (0.500 > 0.350 rad)", active=True)
            time.sleep(0.15)
            assert np.allclose(st._prev_cmd16, st._q16_meas, atol=1e-6)
            res = st.resume()
            assert res["held"] is False
        finally:
            st.close()


def test_tabletop_offset5_reach_clamps_smoothly_and_huge_jump_faults(tmp_path: Path) -> None:
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig, load_station_config

    real_cfg = load_station_config()
    cfg_dict = asdict(StationConfig())
    cfg_dict["leg_profiles"] = dict(real_cfg.leg_profiles)
    cfg_dict["home_profiles"] = dict(real_cfg.home_profiles)
    cfg_dict["head_q"] = list(real_cfg.head_q)
    cfg_dict["z_table_g1"] = float(real_cfg.z_table_g1)
    cfg_dict["delta_t"] = list(real_cfg.delta_t)
    cfg_path = tmp_path / "real_tabletop_cfg.json"
    cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")

    home_q16 = np.asarray(real_cfg.home_profiles["raised"], dtype=np.float64)
    leg_q = np.asarray(real_cfg.leg_profiles["raised"], dtype=np.float64)
    head_q = np.asarray(real_cfg.head_q, dtype=np.float64)
    backend = MockG1Backend(wbc_ready=False)
    backend._left_arm = home_q16[0:7].tolist()
    backend._right_arm = home_q16[8:15].tolist()
    backend._leg_q = leg_q.tolist()
    backend._head_q = head_q.tolist()
    with start_bridge_in_thread(backend=backend, readonly=False, track="track2", stream_hz=30.0, state_hz=60.0) as bridge:
        st = GalbotG1RealStation(
            config_path=cfg_path,
            hpu_url=bridge.url,
            readonly=False,
            track="track2",
            guardrail_mode="tabletop",
            max_playback_speed=0.25,
            view=False,
            settle_s=0.5,
        )
        try:
            st.capture()
            eye6 = rotmat_to_rot6d(np.eye(3, dtype=np.float64)).astype(np.float32)
            # offset=5 style chunk: row 0 jumps ~8.5 cm from tucked raised home pose
            reach = np.zeros((5, 20), dtype=np.float32)
            dp0 = np.array([0.06, -0.04, -0.045], dtype=np.float64)
            dp_step = np.array([0.012, -0.005, -0.005], dtype=np.float64)
            for k in range(5):
                reach[k, 0:3] = (dp0 + k * dp_step).astype(np.float32)
                reach[k, 3:9] = eye6
                reach[k, 13:19] = eye6

            job = st.submit(reach, speed=1.0)
            res = job.done.result(timeout=15.0)
            assert res["faults"] == 0
            assert st.speed == 0.25
            assert "left:tcp_step_clamp" in st.timing["warnings"]
            # Streamed HPU commands stay within carrot lead (<= 0.07 rad of measured)
            jc_cmds = [e for e in backend.command_log if e["op"] == "set_joint_commands"]
            assert len(jc_cmds) >= 1
            for cmd in jc_cmds:
                q_arr = np.asarray(cmd["q14"], dtype=np.float64)
                assert np.all(np.isfinite(q_arr))
                assert float(cmd.get("time_from_start_s", 0.0)) == 0.0

            # Corrupt 0.50 m jump must still trip tcp_step_fault and latch hold
            st.capture()
            bad = np.zeros((5, 20), dtype=np.float32)
            bad[:, 0] = 0.50
            bad[:, 3:9] = eye6
            bad[:, 13:19] = eye6
            with pytest.raises(RuntimeError, match="tcp_step_fault"):
                st.submit(bad)
            assert st.fault_state()["held"] is True
        finally:
            st.close()


def test_pc_fault_hold_stays_resumable_and_home_recovers_with_scaled_duration(tmp_path: Path) -> None:
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig, load_station_config

    real_cfg = load_station_config()
    cfg_dict = asdict(StationConfig())
    cfg_dict["leg_profiles"] = dict(real_cfg.leg_profiles)
    cfg_dict["home_profiles"] = dict(real_cfg.home_profiles)
    cfg_dict["head_q"] = list(real_cfg.head_q)
    cfg_dict["z_table_g1"] = float(real_cfg.z_table_g1)
    cfg_dict["delta_t"] = list(real_cfg.delta_t)
    cfg_path = tmp_path / "home_recover_cfg.json"
    cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")

    home_q16 = np.asarray(real_cfg.home_profiles["raised"], dtype=np.float64)
    displaced = home_q16.copy()
    displaced[1] -= 1.30  # 1.30 rad away at 0.25x requires at least 17.33 s.

    backend = MockG1Backend(wbc_ready=False)
    backend._left_arm = displaced[0:7].tolist()
    backend._right_arm = displaced[8:15].tolist()
    backend._leg_q = list(real_cfg.leg_profiles["raised"])
    backend._head_q = list(real_cfg.head_q)

    with start_bridge_in_thread(backend=backend, readonly=False, track="track2", stream_hz=30.0, state_hz=60.0) as bridge:
        st = GalbotG1RealStation(
            config_path=cfg_path,
            hpu_url=bridge.url,
            readonly=False,
            track="track2",
            guardrail_mode="tabletop",
            max_playback_speed=0.25,
            view=False,
            settle_s=0.5,
        )
        try:
            st.capture()
            # Trigger a PC-side transient fault that issues _send_hpu_hold(...)
            st._latch_submit_fault("simulated transient guardrail fault")
            time.sleep(0.20)
            fstate = st.fault_state()
            assert fstate["held"] is True
            assert fstate["resumable"] is True, f"Expected resumable=True, got {fstate}"
            assert all(f["device"] != "hpu_bridge" for f in fstate["faults"])

            # Capture scaled duration and verify home() clears hold + completes cleanly
            seen_durs: list[float] = []
            import g1_ora.adapters.galbot_g1 as mod_g1
            orig_ramp = mod_g1.QuinticRamp

            def _spy_ramp(*args, **kwargs):
                r = orig_ramp(*args, **kwargs)
                seen_durs.append(r.duration_s)
                return r

            mod_g1.QuinticRamp = _spy_ramp
            try:
                st.home()
            finally:
                mod_g1.QuinticRamp = orig_ramp

            assert seen_durs and seen_durs[0] >= 1.30 / 0.30 / 0.25 - 1e-6
            np.testing.assert_allclose(st._q16_meas, home_q16, atol=np.deg2rad(1))
            with pytest.raises(ValueError, match="Playback speed"):
                st.home(speed=0)
            assert st.fault_state()["held"] is False
            info = st.client.request("get_info")
            assert info["held"] is False and info["faults"] == {}
        finally:
            st.close()


def test_track2_home_requires_new_feedback_and_rejects_unreached_target(monkeypatch):
    from g1_ora.kinematics.ik_7dof import QuinticRamp

    backend = MockG1Backend()
    with start_bridge_in_thread(backend=backend, readonly=False, track="track2") as bridge:
        st = GalbotG1RealStation(hpu_url=bridge.url, readonly=False, track="track2", view=False)
        try:
            monkeypatch.setattr(st, "_send_track2", lambda *args, **kw: None)
            with st.lock:
                q = st._q16_meas.copy()
                st._prev_cmd16 = q.copy()
                st.homing = QuinticRamp(q, q, duration_s=1., start_time=0.)
                st._home_sample_t = 1.
                st._feedback_source_received_s = 1.
                st._step_track2_locked(1., q)
                st._step_track2_locked(1.03, q)
                assert st.homing is not None
                away = q.copy()
                away[2] += np.deg2rad(2)
                st._feedback_source_received_s = 3.1
                with pytest.raises(RuntimeError, match="not reached"):
                    st._step_track2_locked(3.1, away)
                st.homing = None
        finally:
            st.close()


def _mock_sdk_home(backend, wbc):
    poses = backend.get_state()["wbc_poses"]
    return {"lee_pose": poses["lee_pose"], "ree_pose": poses["ree_pose"],
            "ee_frames": list(wbc.ee_frames), "reference_frames": list(wbc.reference_frames)}


def test_track1_home_requires_confirmed_sdk_and_skips_equal_poses(monkeypatch) -> None:
    from g1_ora.config.loader import load_station_config
    from g1_ora.hpu_bridge.backend import W_MAX_M

    cfg = load_station_config()
    leg_target = np.asarray(cfg.leg_profiles[cfg.leg_profile], dtype=np.float64)
    head_target = np.asarray(cfg.head_q, dtype=np.float64)
    q16_target = np.asarray(cfg.home_profiles[cfg.leg_profile], dtype=np.float64)
    backend = MockG1Backend(wbc_ready=True)
    with backend._lock:
        backend._leg_q = leg_target.tolist()
        backend._head_q = head_target.tolist()
        backend._left_arm = q16_target[0:7].tolist()
        backend._right_arm = q16_target[8:15].tolist()
        backend._gripper_widths_m = [W_MAX_M, W_MAX_M]
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1") as bridge:
        st = GalbotG1RealStation(hpu_url=bridge.url, readonly=False, track="track1", view=False)
        try:
            with pytest.raises(ValueError, match="Playback speed"):
                st.home(speed=0.0)
            with st.lock, monkeypatch.context() as patch:
                state = st.client.latest_state()
                patch.setattr(st.client, "latest_state", lambda: {**state, "recv_ts": 0.})
                with pytest.raises(RuntimeError, match="fresh SDK feedback"):
                    st.home()
            # When all joints (leg, head, arms, grippers) match Home, if_away=True skips motion.
            backend.clear_command_log()
            assert st.home(if_away=True)["at_home"]
            assert not backend.command_log

            # if_away=False executes joint-space move_home with ZERO set_end_effector_command calls.
            res = st.home(if_away=False, speed=0.10)
            assert res["home_mode"] == "joint_space"
            ops = [row["op"] for row in backend.command_log]
            assert "set_end_effector_command" not in ops
            assert "set_group_positions" in ops
            assert "set_gripper_command" in ops
        finally:
            st.close()


def test_track1_home_rotation_does_not_skip_ticks_on_slow_ack() -> None:
    from g1_ora.adapters.galbot_g1 import CONTROL_DT, _Track1PosePlayer
    from g1_ora.kinematics.frame_align import wbc_pose_error

    start = np.array([.4, .3, 1., 0., 0., 0., 1.])
    goal = start.copy()
    goal[5:] = [np.sin(np.deg2rad(5)), np.cos(np.deg2rad(5))]
    player = _Track1PosePlayer(CONTROL_DT, start, start, np.zeros(2), 0., homing=True)
    player.enqueue(1, goal[None], start[None], np.zeros((1, 2)), stationary_arms=(False, False))
    sent = np.array([player.sample(t)[0] for t in range(13)])
    np.testing.assert_allclose(sent[0], start)
    np.testing.assert_allclose(sent[-1], goal)
    _, angle = wbc_pose_error(sent[1:], sent[:-1])
    assert np.rad2deg(angle) <= 1.00001


def test_track1_home_ramps_from_latest_sdk_not_cached_hold(monkeypatch) -> None:
    from g1_ora.hpu_bridge.backend import W_MAX_M

    backend = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1") as bridge:
        st = GalbotG1RealStation(hpu_url=bridge.url, readonly=False, track="track1", view=False, settle_s=0.0)
        try:
            leg_target = np.asarray(st.cfg.leg_profiles[st.leg_profile], dtype=np.float64)
            head_target = np.asarray(st.cfg.head_q, dtype=np.float64)
            q16_target = st._home_q16.copy()
            # Match TCP poses to mock home while drifting elbows + leg + head!
            with backend._lock:
                backend._left_arm = q16_target[0:7].copy().tolist()
                backend._left_arm[0] += 0.25
                backend._right_arm = q16_target[8:15].copy().tolist()
                backend._right_arm[0] -= 0.25
                backend._gripper_widths_m = [0.02, 0.03]
            backend.inject_leg_drift(0.10, index=0)
            backend.inject_head_drift(0.05, index=1)
            deadline = time.monotonic() + 2.0
            while not (bridge.server.held and st.watchdog.held):
                assert time.monotonic() < deadline
                time.sleep(0.01)

            # Pre-check failure (e.g. table clearance / collision) must abort BEFORE sending any write RPC.
            backend.clear_command_log()
            orig_z = st.guardrails.config.z_table_g1
            st.guardrails.config.z_table_g1 = 1.25
            try:
                with pytest.raises(RuntimeError, match="Track 1 joint-space Home"):
                    st.home(if_away=True)
                assert not backend.command_log
            finally:
                st.guardrails.config.z_table_g1 = orig_z

            # Fatal HPU fault (sdk_*) still blocks st.home().
            bridge.server._faults["sdk_fatal"] = "fatal controller error"
            deadline = time.monotonic() + 1.0
            while "sdk_fatal" not in (st.client.latest_state() or {}).get("faults", {}):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            try:
                with pytest.raises(RuntimeError, match="Explicit Resume required"):
                    st.home(if_away=True)
                assert not backend.command_log
            finally:
                bridge.server._faults.pop("sdk_fatal", None)
                deadline = time.monotonic() + 1.0
                while "sdk_fatal" in (st.client.latest_state() or {}).get("faults", {}):
                    assert time.monotonic() < deadline
                    time.sleep(0.01)

            # Recover from wbc_torso_head_drift + elbow drift without calling resume() first!
            backend.clear_command_log()
            res = st.home(if_away=True, speed=0.10)
            assert res["home_mode"] == "joint_space"
            assert not res.get("at_home")
            assert bridge.server.held is False
            assert bridge.server.faults == {}
            assert st.watchdog.held is False
            post = backend.get_state()
            np.testing.assert_allclose(post["leg_q"], leg_target, atol=1e-6)
            np.testing.assert_allclose(post["head_q"], head_target, atol=1e-6)
            np.testing.assert_allclose(post["left_arm"], q16_target[0:7], atol=1e-6)
            np.testing.assert_allclose(post["right_arm"], q16_target[8:15], atol=1e-6)
            np.testing.assert_allclose(post["gripper_widths_m"], [W_MAX_M, W_MAX_M], atol=1e-6)
            np.testing.assert_allclose(st._leg_q_ref, leg_target, atol=1e-6)
            np.testing.assert_allclose(st._head_q_ref, head_target, atol=1e-6)
            assert "set_end_effector_command" not in [r["op"] for r in backend.command_log]
            grp_calls = [r for r in backend.command_log if r["op"] == "set_group_positions"]
            assert [r["group"] for r in grp_calls] == ["leg", "head", "left_arm", "right_arm"]
            assert all(r["speed_rad_s"] <= 0.12 + 1e-9 for r in grp_calls)
            assert all(r["speed_rad_s"] <= 0.08 + 1e-9 for r in grp_calls if r["group"] in ("leg", "head"))

            # Regression: real-robot wrist pose with link5/link7 CAD convex-hull overlap (-3.05 mm) must pass pre-check.
            q16_wrist = q16_target.copy()
            q16_wrist[8:15] = [-0.289, 0.6433, -0.6465, 1.9882, 2.1182, -0.3188, 0.897]
            order = st._check_joint_home_path_safety(
                leg_target, leg_target, head_target, head_target, q16_wrist, q16_target
            )
            assert order in (("left_arm", "right_arm"), ("right_arm", "left_arm"), ("both",))
        finally:
            st.close()


def test_station_guardrail_overrides_mismatch_warnings_and_track1_gentle_home(tmp_path: Path, capsys) -> None:
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig
    from g1_ora.hpu_bridge.bridge_server import BridgeSafetyConfig

    # 1. Verify run_g1_station CLI parses --z-margin and --min-inter-arm-dist
    spec = importlib.util.spec_from_file_location("run_g1_station_p4", STATION_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.parse_args(["--adapter", "galbot_g1", "--z-margin", "0.020", "--min-inter-arm-dist", "0.05"])
    assert args.z_margin == pytest.approx(0.020)
    assert args.min_inter_arm_dist == pytest.approx(0.05)

    cfg_path = tmp_path / "p4_cfg.json"
    cfg_obj = StationConfig(z_table_g1=0.72)
    backend = MockG1Backend(wbc_ready=True)
    cfg_obj.track1_wbc.home_profiles["raised"] = _mock_sdk_home(backend, cfg_obj.track1_wbc)
    cfg_path.write_text(json.dumps(asdict(cfg_obj)), encoding="utf-8")

    # 2. HPU has stricter z_floor (0.77 > 0.74), max_tcp_step_m (0.015 < 0.050), min_inter_arm_dist (0.08 > 0.05)
    safety = BridgeSafetyConfig(z_table_g1=0.72, z_margin=0.05, max_tcp_step_m=0.015, min_inter_arm_dist=0.08)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1", safety=safety) as bridge:
        st = GalbotG1RealStation(
            config_path=cfg_path,
            hpu_url=bridge.url,
            readonly=False,
            track="track1",
            guardrail_mode="tabletop",
            max_playback_speed=0.5,
            z_margin=0.020,
            min_inter_arm_dist=0.05,
            view=False,
            settle_s=0.0,
        )
        try:
            assert st.guardrails.config.z_margin == pytest.approx(0.020)
            assert st.guardrails.config.min_inter_arm_dist == pytest.approx(0.05)
            joined = " | ".join(st.guardrail_mismatch_warnings)
            assert "z_floor" in joined
            assert "max_tcp_step_m" in joined
            assert "min_inter_arm_dist" in joined

            # One-time silent speed cap warning when UI asks 1.0x vs max_playback_speed=0.5x
            st.capture()
            chunk = _make_left_only_chunk((0.0, 0.005, 0.005), horizon=5)
            job = st.submit(chunk, speed=1.0)
            job.done.result(timeout=10.0)
            out = capsys.readouterr().out
            assert "capped to --max-speed-scale=0.50x" in out

            # Track 1 home() uses joint-space move_home at <= 0.12 rad/s (no Cartesian commands once homing begins).
            backend.clear_command_log()
            res_home = st.home()
            assert res_home["home_mode"] == "joint_space"
            ops = [r["op"] for r in backend.command_log]
            assert "clear_end_effector_command" in ops
            assert "set_end_effector_command" not in ops[ops.index("clear_end_effector_command"):]
            grp_calls = [r for r in backend.command_log if r["op"] == "set_group_positions"]
            assert grp_calls
            assert all(r["speed_rad_s"] <= 0.12 + 1e-9 for r in grp_calls)

            # Unsafe override values must be rejected
            with pytest.raises(ValueError, match="z_margin"):
                GalbotG1RealStation(
                    config_path=cfg_path, hpu_url=bridge.url, readonly=True, z_margin=0.001, view=False
                )
            with pytest.raises(ValueError, match="min_inter_arm_dist"):
                GalbotG1RealStation(
                    config_path=cfg_path, hpu_url=bridge.url, readonly=True, min_inter_arm_dist=0.01, view=False
                )
        finally:
            st.close()


def test_camera_profile_yam_compact_shapes_and_zero_black_borders() -> None:
    spec = importlib.util.spec_from_file_location("run_g1_station_yam", STATION_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.parse_args([]).camera_profile == "yam_box"
    assert mod.parse_args(["--adapter", "galbot_g1", "--camera-profile", "yam"]).camera_profile == "yam"

    backend = MockG1Backend(wbc_ready=False)
    with start_bridge_in_thread(backend=backend, readonly=True, stream_hz=30.0, state_hz=60.0) as bridge:
        st = GalbotG1RealStation(
            hpu_url=bridge.url,
            readonly=True,
            camera_profile="yam",
            view=False,
            settle_s=0.0,
        )
        try:
            desc = st.describe()
            assert desc["camera_profile"] == "yam"
            assert desc["shapes"] == [(320, 512, 3), (200, 320, 3), (200, 320, 3)]
            cap = st.capture()
            assert [im.shape for im in cap["images"]] == [(320, 512, 3), (200, 320, 3), (200, 320, 3)]
            cov = st.camera_pipeline.top.coverage()
            assert cov["valid_ratio"] == pytest.approx(1.0, abs=1e-4)
        finally:
            st.close()


def test_track2_sdk_fault_aborts_pending_chunk(tmp_path):
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig

    config = tmp_path / "station.json"
    config.write_text(json.dumps(asdict(StationConfig())))
    backend = MockG1Backend(wbc_ready=False)
    calls = []
    def fail(*args, **kwargs):
        calls.append(args)
        return {"status": "FAULT"}

    with start_bridge_in_thread(backend=backend, readonly=False, track="track2") as bridge:
        station = GalbotG1RealStation(config_path=config, hpu_url=bridge.url, readonly=False, view=False)
        try:
            station.capture()
            backend.set_joint_commands = fail
            job = station.submit(_make_left_only_chunk((0., .015, .015)))
            with pytest.raises(RuntimeError, match="FAULT"):
                job.done.result(timeout=5)
            time.sleep(.2)
            assert station.watchdog.held and bridge.server.held
            assert not station.jobs and not station.pending and station.anchor20 is None
            assert len(calls) == 2  # failed command plus one hold attempt
            assert not any(c["op"] == "set_gripper_command" for c in backend.command_log)
        finally:
            station.close()


def test_track2_detects_frozen_arm_with_successful_sdk_ack(tmp_path):
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig

    config = tmp_path / "station.json"
    config.write_text(json.dumps(asdict(StationConfig())))
    backend = MockG1Backend(wbc_ready=False)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track2") as bridge:
        station = GalbotG1RealStation(config_path=config, hpu_url=bridge.url, readonly=False,
                                      view=False, max_playback_speed=.25)
        try:
            station.capture()
            backend.set_joint_commands = lambda *args, **kwargs: {"status": "SUCCESS"}
            job = station.submit(_make_left_only_chunk((0., .025, .015)))
            with pytest.raises(RuntimeError, match="unchanged"):
                job.done.result(timeout=5)
            assert "feedback_stalled" in station.watchdog.faults
            assert station.anchor20 is None and not station.jobs
        finally:
            station.close()


def _make_entry_offset_chunk(
    dp0_left: tuple[float, float, float],
    dp_intra_left: tuple[float, float, float] = (0.005, 0.0, 0.0),
    drot0_left: np.ndarray | None = None,
    drot_intra_left: np.ndarray | None = None,
    horizon: int = 5,
) -> np.ndarray:
    """Build a relative action chunk whose row=0 jumps by dp0_left/drot0_left from anchor."""
    eye6 = rotmat_to_rot6d(np.eye(3, dtype=np.float64)).astype(np.float32)
    chunk = np.zeros((horizon, 20), dtype=np.float32)
    dp0 = np.asarray(dp0_left, dtype=np.float64)
    dpi = np.asarray(dp_intra_left, dtype=np.float64)
    r_cur = np.eye(3, dtype=np.float64) if drot0_left is None else np.asarray(drot0_left, dtype=np.float64)
    r_step = np.eye(3, dtype=np.float64) if drot_intra_left is None else np.asarray(drot_intra_left, dtype=np.float64)
    for k in range(horizon):
        chunk[k, 0:3] = (dp0 + k * dpi).astype(np.float32)
        chunk[k, 3:9] = rotmat_to_rot6d(r_cur).astype(np.float32)
        chunk[k, 13:19] = eye6
        r_cur = r_cur @ r_step
    return chunk


def test_track1_entry_80mm_subdivision_and_over_80mm_rejection(tmp_path: Path) -> None:
    from dataclasses import asdict
    from g1_ora.adapters.galbot_g1 import _quat_angle_xyzw, _wbc_grasp_pose
    from g1_ora.config.loader import StationConfig
    from g1_ora.hpu_bridge.bridge_server import BridgeSafetyConfig

    cfg_path = tmp_path / "t1_dry_run.json"
    cfg_obj = StationConfig(z_table_g1=0.75)
    cfg_obj.guardrails["z_margin"] = 0.050
    cfg_obj.guardrails["max_tcp_step_m"] = 0.015
    cfg_path.write_text(json.dumps(asdict(cfg_obj)), encoding="utf-8")
    safety = BridgeSafetyConfig(z_table_g1=0.75, z_margin=0.050, max_tcp_step_m=0.015)

    backend = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1", safety=safety) as bridge:
        st = GalbotG1RealStation(
            config_path=cfg_path,
            hpu_url=bridge.url,
            readonly=False,
            track="track1",
            guardrail_mode="dry_run",
            max_playback_speed=0.25,
            view=False,
            settle_s=0.0,
        )
        try:
            assert st.guardrails.config.z_floor == pytest.approx(0.800)
            assert st.guardrails.config.max_tcp_step_m == pytest.approx(0.015)

            # 1) 51 mm grasp entry jump with ~12 deg rotation (~70 mm mount) subdivides cleanly with 0 HPU warnings
            cap = st.capture()
            anchor = cap["state"].astype(np.float64)
            chunk_ok = _make_entry_offset_chunk(
                dp0_left=(0.049, -0.012, -0.004),
                dp_intra_left=(0.005, 0.0, 0.0),
                drot0_left=_rot_z(math.radians(12.0)),
                horizon=5,
            )
            (p_l_end, r_l_end, _), _ = decode_action_row(chunk_ok[-1], anchor, delta_t=st.kin.delta_t)
            exp_mount_end = pose_to_mount_xyzw(p_l_end, r_l_end)

            seen_warnings: list[str] = []
            orig_validate = bridge.server._validate_and_clamp_ee_poses

            def _spy_validate(*args, **kwargs):
                res = orig_validate(*args, **kwargs)
                if res[2]:
                    seen_warnings.extend(res[2])
                return res

            bridge.server._validate_and_clamp_ee_poses = _spy_validate
            try:
                job = st.submit(chunk_ok, speed=0.25)
                res = job.done.result(timeout=15.0)
            finally:
                bridge.server._validate_and_clamp_ee_poses = orig_validate

            assert res["faults"] == 0
            assert seen_warnings == [], f"Unexpected HPU warnings: {seen_warnings}"
            ee_cmds = [np.asarray(e["poses_xyzw"][0], dtype=np.float64) for e in backend.command_log if e["op"] == "set_end_effector_command"]
            assert len(ee_cmds) >= 10
            for a, b in zip(ee_cmds[:-1], ee_cmds[1:]):
                step_m = float(np.linalg.norm(b[:3] - a[:3]))
                ga, _ = _wbc_grasp_pose(a)
                gb, _ = _wbc_grasp_pose(b)
                step_g = float(np.linalg.norm(gb - ga))
                rot_d = math.degrees(_quat_angle_xyzw(a[3:7], b[3:7]))
                assert step_m <= 0.015 + 1e-6
                assert step_g <= 0.015 + 1e-6
                assert rot_d <= 5.0 + 1e-4
            assert float(np.linalg.norm(ee_cmds[-1][:3] - exp_mount_end[:3])) < 1e-4

            # 2) >80 mm grasp entry jump rejected immediately with 0 EE commands sent
            backend.clear_command_log()
            st.capture()
            bad_grasp = _make_entry_offset_chunk(dp0_left=(0.081, 0.0, 0.0), horizon=5)
            with pytest.raises(RuntimeError, match="tcp_step_fault"):
                st.submit(bad_grasp, speed=0.25)
            assert st.fault_state()["held"] is True
            assert not any(e["op"] == "set_end_effector_command" for e in backend.command_log)
            st.resume()

            # 3) 50 mm grasp + rotation producing >80 mm mount jump rejected immediately
            backend.clear_command_log()
            st.capture()
            # 20 deg yaw on 0.17246 m offset adds ~60 mm tangential mount displacement -> mount > 80 mm while grasp = 50 mm
            bad_mount = _make_entry_offset_chunk(
                dp0_left=(0.0, 0.050, 0.0),
                drot0_left=_rot_z(math.radians(-20.0)),
                horizon=5,
            )
            with pytest.raises(RuntimeError, match="entry_mount"):
                st.submit(bad_mount, speed=0.25)
            assert st.fault_state()["held"] is True
            assert not any(e["op"] == "set_end_effector_command" for e in backend.command_log)
            st.resume()

            # 4) >30 deg entry rotation (0 mm grasp translation) rejected immediately
            backend.clear_command_log()
            st.capture()
            bad_rot = _make_entry_offset_chunk(dp0_left=(0.0, 0.0, 0.0), drot0_left=_rot_z(math.radians(35.0)), horizon=5)
            with pytest.raises(RuntimeError, match="rot_step_fault"):
                st.submit(bad_rot, speed=0.25)
            assert st.fault_state()["held"] is True
            assert not any(e["op"] == "set_end_effector_command" for e in backend.command_log)
            st.resume()

            # 5) Continuous 20 mm intra-row grasp + wrist rotation subdivides cleanly at 0.15x (0 HPU warnings)
            backend.clear_command_log()
            st.capture()
            st.max_playback_speed = 0.15
            anchor = st.capture()["state"].astype(np.float64)
            chunk_intra_ok = _make_entry_offset_chunk(
                dp0_left=(0.010, 0.0, 0.0),
                dp_intra_left=(0.018, 0.005, 0.0),
                drot_intra_left=_rot_z(math.radians(1.5)),
                horizon=5,
            )
            (p_l_i_end, r_l_i_end, _), _ = decode_action_row(chunk_intra_ok[-1], anchor, delta_t=st.kin.delta_t)
            exp_mount_i_end = pose_to_mount_xyzw(p_l_i_end, r_l_i_end)
            seen_intra_warnings: list[str] = []
            orig_validate2 = bridge.server._validate_and_clamp_ee_poses

            def _spy_validate2(*args, **kwargs):
                res = orig_validate2(*args, **kwargs)
                if res[2]:
                    seen_intra_warnings.extend(res[2])
                return res

            bridge.server._validate_and_clamp_ee_poses = _spy_validate2
            try:
                job_i1 = st.submit(chunk_intra_ok, speed=0.15)
                # Chain a second continuous chunk immediately while chunk 1 is playing (no idle reset)
                chunk_intra_cont = _make_entry_offset_chunk(
                    dp0_left=(0.082, 0.020, 0.0),
                    dp_intra_left=(-0.020, -0.006, 0.0),
                    drot0_left=_rot_z(math.radians(6.0)),
                    drot_intra_left=_rot_z(math.radians(-1.5)),
                    horizon=5,
                )
                (p_l_c_end, r_l_c_end, _), _ = decode_action_row(chunk_intra_cont[-1], anchor, delta_t=st.kin.delta_t)
                exp_mount_c_end = pose_to_mount_xyzw(p_l_c_end, r_l_c_end)
                job_i2 = st.submit(chunk_intra_cont, speed=0.15)
                res_i1 = job_i1.done.result(timeout=20.0)
                res_i2 = job_i2.done.result(timeout=20.0)
            finally:
                bridge.server._validate_and_clamp_ee_poses = orig_validate2

            assert res_i1["faults"] == 0 and res_i2["faults"] == 0
            assert not res_i1.get("skipped") and not res_i2.get("skipped")
            assert seen_intra_warnings == [], f"Unexpected HPU warnings: {seen_intra_warnings}"
            ee_i = [np.asarray(e["poses_xyzw"][0], dtype=np.float64) for e in backend.command_log if e["op"] == "set_end_effector_command"]
            assert len(ee_i) >= 20
            for a, b in zip(ee_i[:-1], ee_i[1:]):
                assert float(np.linalg.norm(b[:3] - a[:3])) <= 0.00225 + 1e-5
                ga, _ = _wbc_grasp_pose(a)
                gb, _ = _wbc_grasp_pose(b)
                assert float(np.linalg.norm(gb - ga)) <= 0.00225 + 1e-5
                assert math.degrees(_quat_angle_xyzw(a[3:7], b[3:7])) <= 0.75 + 1e-3
            assert float(np.linalg.norm(ee_i[-1][:3] - exp_mount_c_end[:3])) < 1e-4

            # 6) >25 mm intra-row grasp jump (row=1) rejected immediately
            backend.clear_command_log()
            st.capture()
            bad_intra_g = _make_entry_offset_chunk(dp0_left=(0.010, 0.0, 0.0), dp_intra_left=(0.026, 0.0, 0.0), horizon=5)
            with pytest.raises(RuntimeError, match="intra_tcp_step_fault"):
                st.submit(bad_intra_g, speed=0.15)
            assert st.fault_state()["held"] is True
            assert not any(e["op"] == "set_end_effector_command" for e in backend.command_log)
            st.resume()

            # 7) 18 mm intra-row grasp + rotation yielding >25 mm mount jump rejected immediately
            backend.clear_command_log()
            st.capture()
            bad_intra_m = _make_entry_offset_chunk(
                dp0_left=(0.0, 0.010, 0.0),
                dp_intra_left=(0.0, 0.018, 0.0),
                drot_intra_left=_rot_z(math.radians(-4.0)),
                horizon=5,
            )
            with pytest.raises(RuntimeError, match="intra_tcp_step_fault"):
                st.submit(bad_intra_m, speed=0.15)
            assert st.fault_state()["held"] is True
            assert not any(e["op"] == "set_end_effector_command" for e in backend.command_log)
        finally:
            st.close()


def test_track1_full_interpolated_path_checks_mount_grasp_and_arc_swing(tmp_path: Path) -> None:
    from dataclasses import asdict
    from g1_ora.adapters.galbot_g1 import _check_track1_pose_safety, _wbc_grasp_pose
    from g1_ora.config.loader import StationConfig
    from g1_ora.safety.guardrails import GuardrailConfig

    cfg_path = tmp_path / "t1_path.json"
    cfg_obj = StationConfig(z_table_g1=0.75)
    cfg_obj.guardrails["z_margin"] = 0.050
    cfg_obj.guardrails["max_tcp_step_m"] = 0.015
    cfg_path.write_text(json.dumps(asdict(cfg_obj)), encoding="utf-8")

    # 1) Mount workspace / torso intrusion check catches mount even when grasp is safe
    guard = GuardrailConfig.for_real_dry_run(z_table_g1=0.75)
    safe_r = np.array([0.45, -0.30, 1.00, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    torso_m_l = np.array([0.20, 0.15, 1.00, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)  # grasp x=0.372 safe, mount x=0.20 in torso!
    errs = _check_track1_pose_safety(torso_m_l, safe_r, guard)
    assert "left:torso_bbox" in errs

    # 2) Mid-interpolation grasp arc dip below z_floor=0.800 m rejected BEFORE any EE command
    backend = MockG1Backend(wbc_ready=True)
    # Place left arm facing downward/forward so both endpoints have grasp_z >= 0.800 m
    # while shortest-arc pitch rotation dips grasp_z below 0.800 m mid-way.
    with backend._lock:
        # Start near z=0.803 m pointing slightly down (+12 deg pitch) -> grasp_z = 0.970 - 0.17246*sin(12deg)
        # Wait: set mount_z = 0.970 m, pitch around Y by +80 deg -> grasp_z = 0.970 - 0.17246*sin(80deg) = 0.80015 m
        q_start = rotmat_to_quat_xyzw(_rot_y(math.radians(78.0)))
        backend._lee_pose = [0.42, 0.30, 0.970, *q_start.tolist()]
    with start_bridge_in_thread(backend=backend, readonly=True, track="track1") as bridge:
        st = GalbotG1RealStation(
            config_path=cfg_path,
            hpu_url=bridge.url,
            readonly=True,
            track="track1",
            guardrail_mode="dry_run",
            view=False,
            settle_s=0.0,
        )
        try:
            st.capture()
            # Confirm start pose itself is safely above z_floor=0.800 m
            g_start, _ = _wbc_grasp_pose(np.asarray(backend._lee_pose, dtype=np.float64))
            assert g_start[2] >= 0.800
            # Swing pitch from +78 deg across +90 deg (straight down, grasp_z = 0.7975 < 0.800) to +102 deg (+24 deg entry rot)
            chunk_arc = _make_entry_offset_chunk(dp0_left=(0.0, 0.0, 0.0), drot0_left=_rot_y(math.radians(24.0)), horizon=1)
            with pytest.raises(RuntimeError, match="z_floor_violation"):
                st.submit(chunk_arc, speed=0.25)
            assert not backend.command_log
        finally:
            st.close()


def test_track1_normal_player_anti_skip_under_200ms_plus_stalls() -> None:
    from g1_ora.adapters.galbot_g1 import CONTROL_DT, _Track1PosePlayer, _quat_angle_xyzw, _wbc_grasp_pose

    start_l = np.array([0.45, 0.30, 1.00, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    start_r = np.array([0.45, -0.30, 1.00, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q_rot = rotmat_to_quat_xyzw(_rot_z(math.radians(10.0)))
    # Row 0: 75 mm mount jump; Row 1: 16.3 mm intra-row mount lever-arm jump
    r0 = start_l.copy()
    r0[:3] += [0.075, 0.0, 0.0]
    r0[3:7] = q_rot
    r1 = r0.copy()
    r1[:3] += [0.0163, 0.0, 0.0]

    for speed, max_exp_m, max_exp_deg in (
        (0.10, 0.00150, 0.50),
        (0.15, 0.00225, 0.75),
        (0.25, 0.00375, 1.25),
        (1.0, 0.015, 5.0),
    ):
        player = _Track1PosePlayer(CONTROL_DT / speed, start_l, start_r, np.zeros(2), 0.0, max_step_m=0.015, homing=False)
        player.enqueue(1.0, np.stack([r0, r1], axis=0), np.stack([start_r, start_r], axis=0), np.zeros((2, 2)))
        t = 0.0
        samples = []
        for idx in range(200):
            # Inject 250 ms and 500 ms loop stalls
            if idx == 3:
                t += 0.250
            elif idx == 8:
                t += 0.500
            else:
                t += CONTROL_DT
            ml, mr, _ = player.sample(t)
            samples.append((ml, mr))
            if player.active_identity is None and not player.nq:
                break
        assert player.active_identity is None and not player.nq
        ls = [s[0] for s in samples]
        np.testing.assert_allclose(ls[-1], r1, atol=1e-9)
        for a, b in zip(ls[:-1], ls[1:]):
            dm = float(np.linalg.norm(b[:3] - a[:3]))
            ga, _ = _wbc_grasp_pose(a)
            gb, _ = _wbc_grasp_pose(b)
            dg = float(np.linalg.norm(gb - ga))
            dr = math.degrees(_quat_angle_xyzw(a[3:7], b[3:7]))
            assert dm <= max_exp_m + 1e-6
            assert dg <= max_exp_m + 1e-6
            assert dr <= max_exp_deg + 1e-4


def test_track1_expired_action_and_feedback_not_following(tmp_path: Path) -> None:
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig
    from g1_ora.hpu_bridge.bridge_server import BridgeSafetyConfig

    cfg_path = tmp_path / "t1_stale.json"
    cfg_obj = StationConfig(z_table_g1=0.75)
    cfg_obj.guardrails["z_margin"] = 0.050
    cfg_obj.guardrails["max_tcp_step_m"] = 0.015
    cfg_path.write_text(json.dumps(asdict(cfg_obj)), encoding="utf-8")
    safety = BridgeSafetyConfig(z_table_g1=0.75, z_margin=0.050, max_tcp_step_m=0.015)

    backend = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1", safety=safety) as bridge:
        st = GalbotG1RealStation(
            config_path=cfg_path,
            hpu_url=bridge.url,
            readonly=False,
            track="track1",
            guardrail_mode="dry_run",
            max_playback_speed=0.25,
            view=False,
            settle_s=0.0,
        )
        try:
            chunk = _make_entry_offset_chunk(dp0_left=(0.045, 0.0, 0.0), dp_intra_left=(0.004, 0.0, 0.0), horizon=5)

            # 1) Expired anchor age -> skipped cleanly, 0 EE commands
            st.capture()
            with st.lock:
                st._anchor_ts = time.monotonic() - (st.track1_max_anchor_age_s + 5.0)
            backend.clear_command_log()
            job_exp = st.submit(chunk, speed=0.25)
            assert job_exp.skipped is True
            assert "expired" in job_exp.done.result(timeout=2.0)["skipped"]
            assert not any(e["op"] == "set_end_effector_command" for e in backend.command_log)

            # 2) Arm moved while idle (>30 mm) between capture() and submit() -> skipped cleanly
            st.capture()
            with backend._lock:
                backend._lee_pose[0] += 0.040
            deadline = time.monotonic() + 1.0
            while abs(st.client.latest_state()["wbc_poses"]["lee_pose"][0] - backend._lee_pose[0]) > 1e-6:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            backend.clear_command_log()
            job_moved = st.submit(chunk, speed=0.25)
            assert job_moved.skipped is True
            assert "moved" in job_moved.done.result(timeout=2.0)["skipped"]
            assert not any(e["op"] == "set_end_effector_command" for e in backend.command_log)

            # 3) Queued chunk expired before dequeue -> skipped cleanly
            st.capture()
            with st.lock:
                old_ver = st._anchor_version
                st._anchor_version += 1
                expired_job = st.submit(chunk, speed=0.25) if False else None
                # Directly enqueue a chunk whose metadata is already expired
                from g1_ora.adapters.galbot_g1_sim import Job as _Job
                q_job = _Job(max(time.monotonic(), st.last_identity + 1e-6), np.zeros((1, 16)), np.zeros(2, dtype=bool))
                st.last_identity = q_job.identity
                q_job.knots[:, 0:7] = backend.get_state()["wbc_poses"]["lee_pose"]
                q_job.knots[:, 8:15] = backend.get_state()["wbc_poses"]["ree_pose"]
                st._job_meta[q_job.identity] = {"anchor_version": old_ver, "expires_at": time.monotonic() - 1.0}
                st.lease = True
                st.gravity_mode = False
                st.pending.append(q_job)
            assert q_job.done.result(timeout=2.0).get("skipped") == "expired Track 1 chunk"
            del expired_job

            # 4) Frozen WBC feedback with SDK SUCCESS -> latches feedback_stalled + HPU hold
            orig_set_ee = backend.set_end_effector_command
            backend.set_end_effector_command = lambda poses, ee, ref: {"status": "SUCCESS"}
            st.capture()
            job_stall = st.submit(chunk, speed=0.25)
            with pytest.raises(RuntimeError, match="feedback_stalled|unchanged"):
                job_stall.done.result(timeout=5.0)
            assert "feedback_stalled" in st.watchdog.faults
            deadline = time.monotonic() + 1.0
            while not bridge.server.held and time.monotonic() < deadline:
                time.sleep(0.01)
            assert bridge.server.held is True
            backend.set_end_effector_command = orig_set_ee
            deadline = time.monotonic() + 1.0
            while "feedback_stalled" in st.watchdog.live and time.monotonic() < deadline:
                time.sleep(0.02)
            assert st.resume()["held"] is False

            # 5) Lagging WBC feedback (>30 mm behind command while slowly updating) -> latches wbc_tracking_error
            def _lagging_set_ee(poses, ee, ref):
                with backend._lock:
                    backend._lee_pose[0] += 0.0002  # moves slightly so not frozen, but lags > 30 mm!
                    backend._ree_pose = list(poses[1])
                return {"status": "SUCCESS"}

            backend.set_end_effector_command = _lagging_set_ee
            st.capture()
            chunk_lag = _make_entry_offset_chunk(dp0_left=(0.060, 0.0, 0.0), dp_intra_left=(0.004, 0.0, 0.0), horizon=5)
            job_lag = st.submit(chunk_lag, speed=0.25)
            with pytest.raises(RuntimeError, match="wbc_tracking_error|not following"):
                job_lag.done.result(timeout=8.0)
            assert "wbc_tracking_error" in st.watchdog.faults
            deadline = time.monotonic() + 1.0
            while not bridge.server.held and time.monotonic() < deadline:
                time.sleep(0.01)
            assert bridge.server.held is True
        finally:
            st.close()


def test_track1_sdk_table_height_does_not_affect_track2_and_dynamic_switch(tmp_path: Path) -> None:
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig
    from g1_ora.hpu_bridge.bridge_server import BridgeSafetyConfig

    cfg_obj = StationConfig(z_table_g1=0.75)
    cfg_obj.track1_wbc.z_table_sdk_m = 0.7156
    cfg_obj.guardrails["z_margin"] = 0.050
    cfg_obj.guardrails["max_tcp_step_m"] = 0.015
    cfg_path = tmp_path / "iso_t1_t2.json"
    cfg_path.write_text(json.dumps(asdict(cfg_obj)), encoding="utf-8")

    safety = BridgeSafetyConfig(
        z_table_g1=0.75,
        z_table_sdk_m=0.7156,
        z_margin=0.050,
        max_tcp_step_m=0.015,
    )
    backend = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track2", safety=safety) as bridge:
        # 1. Live Track 1 switches bridge from track2 -> track1 and gets 0.7656 m
        st1 = GalbotG1RealStation(
            config_path=cfg_path,
            hpu_url=bridge.url,
            readonly=False,
            track="track1",
            guardrail_mode="dry_run",
            max_playback_speed=0.15,
            view=False,
            settle_s=0.0,
        )
        try:
            assert st1.guardrails.config.z_table_g1 == pytest.approx(0.7156)
            assert st1.guardrails.config.z_floor == pytest.approx(0.7656)
            assert not any("z_floor" in w for w in st1.guardrail_mismatch_warnings)
            assert bridge.server.track == "track1"

            # 2. Readonly Track 2 connecting while bridge is on track1 must STILL keep Track 2 MJCF floor 0.800 m
            st2_ro = GalbotG1RealStation(
                config_path=cfg_path,
                hpu_url=bridge.url,
                readonly=True,
                track="track2",
                guardrail_mode="dry_run",
                max_playback_speed=0.15,
                view=False,
                settle_s=0.0,
            )
            try:
                assert st2_ro.guardrails.config.z_table_g1 == pytest.approx(0.750)
                assert st2_ro.guardrails.config.z_floor == pytest.approx(0.800)
                assert st2_ro.guardrails.config.elbow_z_floor == pytest.approx(0.780)
                assert not any("z_floor" in w for w in st2_ro.guardrail_mismatch_warnings)
            finally:
                st2_ro.close()
        finally:
            st1.close()

        # 3. Live Track 2 switches bridge back from track1 -> track2 and stays at 0.800 m
        st2 = GalbotG1RealStation(
            config_path=cfg_path,
            hpu_url=bridge.url,
            readonly=False,
            track="track2",
            guardrail_mode="dry_run",
            max_playback_speed=0.15,
            view=False,
            settle_s=0.0,
        )
        try:
            assert bridge.server.track == "track2"
            assert st2.guardrails.config.z_table_g1 == pytest.approx(0.750)
            assert st2.guardrails.config.z_floor == pytest.approx(0.800)
            assert st2.guardrails.config.elbow_z_floor == pytest.approx(0.780)
            assert not any("z_floor" in w for w in st2.guardrail_mismatch_warnings)
        finally:
            st2.close()


def test_track1_accepts_reasoning_turn_anchor_age_and_pilot_handles_skip(tmp_path: Path) -> None:
    import asyncio
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig
    from g1_ora.hpu_bridge.bridge_server import BridgeSafetyConfig
    from ora.playground.server import Pilot

    cfg_path = tmp_path / "t1_reason_age.json"
    cfg_obj = StationConfig(z_table_g1=0.75)
    cfg_obj.guardrails["z_margin"] = 0.050
    cfg_obj.guardrails["max_tcp_step_m"] = 0.015
    cfg_path.write_text(json.dumps(asdict(cfg_obj)), encoding="utf-8")
    safety = BridgeSafetyConfig(z_table_g1=0.75, z_margin=0.050, max_tcp_step_m=0.015)

    # Part A: 10s anchor age (typical Turn 0 reasoning delay) with stationary robot is accepted.
    backend = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1", safety=safety) as bridge:
        st = GalbotG1RealStation(
            config_path=cfg_path,
            hpu_url=bridge.url,
            readonly=False,
            track="track1",
            guardrail_mode="dry_run",
            max_playback_speed=0.25,
            view=False,
            settle_s=0.0,
        )
        try:
            chunk = _make_entry_offset_chunk(dp0_left=(0.045, 0.0, 0.0), dp_intra_left=(0.004, 0.0, 0.0), horizon=5)
            st.capture()
            with st.lock:
                st._anchor_ts = time.monotonic() - 10.0
            backend.clear_command_log()
            job = st.submit(chunk, speed=0.25)
            assert job.skipped is False
            res = job.done.result(timeout=5.0)
            assert res.get("skipped") is None
            assert any(e["op"] == "set_end_effector_command" for e in backend.command_log)
        finally:
            st.close()

    # Part B: Pilot stops and notifies UI when an inflight pipelined chunk is skipped.
    class _FakeWs:
        def __init__(self) -> None:
            self.sent: list[dict] = []

        async def send(self, data: bytes) -> None:
            self.sent.append(msgpack.unpackb(data, raw=False))

    fake_ws = _FakeWs()
    pilot = Pilot()
    pilot.browser_model = fake_ws
    pilot.on = True
    pilot.wait = None
    pilot.inflight = "pilot-4"

    skipped_reply = msgpack.packb(
        {
            "type": "reply",
            "id": "pilot-4",
            "metrics": {"skipped": "expired Track 1 anchor (31.0s > 30.0s)"},
        }
    )
    asyncio.run(pilot.station_down(skipped_reply))
    assert pilot.on is False
    assert fake_ws.sent == [
        {
            "type": "pilot_stopped",
            "reason": "chunk skipped: expired Track 1 anchor (31.0s > 30.0s)",
        }
    ]

    # When pilot is already stopped (e.g. after Home/Reset), do not emit pilot_stopped.
    fake_ws.sent.clear()
    pilot.on = False
    pilot.wait = None
    pilot.inflight = "pilot-5"
    asyncio.run(pilot.station_down(msgpack.packb(
        {
            "type": "reply",
            "id": "pilot-5",
            "metrics": {"skipped": "expired Track 1 anchor (31.0s > 30.0s)"},
        }
    )))
    assert fake_ws.sent == []


def test_track1_late_pipeline_anchor_drift_at_quarter_speed(tmp_path):
    """At chunk start the policy sees the previous pose. A late result must not run."""
    from dataclasses import asdict
    from g1_ora.config.loader import StationConfig

    config = tmp_path / "station.json"
    config.write_text(json.dumps(asdict(StationConfig())))
    backend = MockG1Backend(wbc_ready=True)
    backend._lee_pose = [0.42, 0.27, 1.08, 0., 0., 0., 1.]
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1") as bridge:
        st = GalbotG1RealStation(config_path=config, hpu_url=bridge.url, readonly=False, track="track1",
                                 view=False, max_playback_speed=.25, settle_s=0.)
        try:
            st.capture()
            chunk = _make_entry_offset_chunk((.0245, 0., 0.), drot0_left=_rot_x(math.radians(14)))
            job = st.submit(chunk, speed=.25)
            cap = st.capture_started(job, lambda im: b"").result(timeout=3)
            assert cap is not None
            assert not job.done.result(timeout=6).get("skipped")
            deadline = time.monotonic() + 2
            while abs(st.client.latest_state()["wbc_poses"]["lee_pose"][0] - .4645) > 1e-5:
                assert time.monotonic() < deadline
                time.sleep(.01)
            late = st.submit(chunk, speed=.25)
            assert late.skipped and st.anchor20 is None and not st.pending
            metrics = late.done.result()
            assert "44.5mm, 14.0deg" in metrics["skipped"]
            drift = metrics["anchor_diagnostics"]
            assert drift["source"] == "chunk_start" and drift["source_job"] == job.identity
            assert drift["hold_error_mm"] < .01 and drift["hold_error_deg"] < .01
            assert drift["drift_mm"] == pytest.approx(44.5, abs=.01)
            assert drift["drift_deg"] == pytest.approx(14., abs=.01)
        finally:
            st.close()


def test_track1_native_clamp_in_mock_wbc_and_strict_rejection(tmp_path):
    from dataclasses import asdict
    from g1_ora.adapters.galbot_g1 import Track1GuardrailError, _wbc_grasp_pose
    from g1_ora.config.loader import StationConfig
    from g1_ora.hpu_bridge.bridge_server import BridgeSafetyConfig

    config = tmp_path / "station.json"
    cfg = StationConfig(z_table_g1=.75)
    cfg.track1_wbc.z_table_sdk_m = .7156
    cfg.guardrails["track1_finger_clearance_m"] = .010
    config.write_text(json.dumps(asdict(cfg)))
    safety = BridgeSafetyConfig(z_table_g1=.75, z_table_sdk_m=.7156, z_margin=.05)
    floor = safety.z_floor_for_track("track1")
    backend = MockG1Backend(wbc_ready=True)
    backend._lee_pose = pose_to_mount_xyzw(np.array([.5, .27, floor + .020]), _rot_y(math.pi/2)).tolist()
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1", safety=safety) as bridge:
        st = GalbotG1RealStation(config_path=config, hpu_url=bridge.url, readonly=False, track="track1",
                                 view=False, max_playback_speed=.25, settle_s=0.)
        try:
            assert st.describe()["presets"]["real"]["playback_speed"] == .25
            st.capture()
            assert st.guardrails.config.z_floor == pytest.approx(.7256)
            # Reproduce a five-row descent ending 25.64 mm below the HPU
            # grasp floor. Rotation makes uncorrected SLERP samples dip too.
            chunk = _make_entry_offset_chunk((0., 0., -.02882), (0., 0., -.004205),
                                             drot_intra_left=_rot_y(math.radians(.6)))
            original = chunk.copy()
            job = st.submit(chunk, speed=.25)
            assert job.done.result(timeout=5)["faults"] == 0
            np.testing.assert_array_equal(chunk, original)
            corrections = job.plan_diagnostics["z_corrections"]
            assert [c["row"] for c in corrections] == list(range(5))
            assert all(c["side"] == "left" for c in corrections)
            assert corrections[-1]["dz_m"] == pytest.approx(.02664, abs=1e-6)
            assert job.plan_diagnostics["z_floor_m"] == pytest.approx(.7656)
            assert job.plan_diagnostics["z_tracking_margin_m"] == .001
            sent = [np.asarray(e["poses_xyzw"][0]) for e in backend.command_log if e["op"] == "set_end_effector_command"]
            assert sent and min(min(m[2], _wbc_grasp_pose(m)[0][2]) for m in sent) >= floor + .001 - 1e-12
            assert _wbc_grasp_pose(sent[-1])[0][2] == pytest.approx(floor + .001, abs=1e-7)
            assert all(np.linalg.norm(a[:3] - b[:3]) <= .00375 + 1e-6 for a,b in zip(sent, sent[1:]))
            st.capture()
            st.guardrails.config.strict_z_floor = True
            with pytest.raises(Track1GuardrailError, match="z_floor_violation") as err:
                st.submit(_make_entry_offset_chunk((0., 0., -.020), horizon=1), speed=.25)
            diag = err.value.plan_diagnostics
            assert diag["failure"]["grasp_z_m"][0] < floor
            assert len(diag["anchor20"]) == 20 and diag["failure"]["finger_z_m"][0] > .7156
            assert st.watchdog.held
            assert "target_vs_floor=" in str(err.value) and "finger_gap=" in str(err.value)
            assert any("sample_vs_floor=" in fault["first"] for fault in st.fault_state()["faults"])
        finally:
            st.close()


def test_track1_lift_never_bypasses_other_guards_or_changes_start(tmp_path):
    from dataclasses import asdict
    from g1_ora.adapters.galbot_g1 import Track1GuardrailError, _wbc_grasp_pose
    from g1_ora.config.loader import StationConfig
    from g1_ora.kinematics.frame_align import encode_state20

    cfg = tmp_path / "station.json"
    cfg.write_text(json.dumps(asdict(StationConfig(z_table_g1=.75))))
    backend = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend, readonly=True, track="track1") as bridge:
        st = GalbotG1RealStation(config_path=cfg, hpu_url=bridge.url, readonly=True, track="track1",
                                 view=False, max_playback_speed=.15, settle_s=0.)
        try:
            assert st.describe()["presets"]["real"]["playback_speed"] == .15
            r = _rot_y(math.pi / 2)
            right = np.asarray(backend._ree_pose)
            pr, rr = _wbc_grasp_pose(right)
            floor = st.guardrails.config.z_floor
            hpu = st.hpu_info["safety"]

            def check(dz, *, start=.020, rot=r, delta=None, dx=0.):
                pl = np.array([.50, .27, floor + start])
                anchor = encode_state20(pl, rot, 0., pr, rr, 0., st.delta_t)
                chunk = _make_entry_offset_chunk((dx, 0., dz), drot0_left=delta, horizon=1)
                diag = {}
                result = st._check_track1_goals(chunk, anchor, pose_to_mount_xyzw(pl, rot), right,
                                                speed_f=.25, diagnostics=diag)
                return result[5], diag

            # Both strict modes veto lifting and the higher floor wins.
            assert not check(-.022)[0]
            st.guardrails.config.strict_z_floor = True
            assert check(-.022)[0]
            st.guardrails.config.strict_z_floor = False
            hpu["strict_z_floor"] = True
            assert check(-.022)[0]
            hpu["strict_z_floor"] = False
            hpu["z_floor_track1"] = floor + .005
            reasons, diag = check(-.022)
            assert not reasons and diag["z_corrections"][0]["dz_m"] == pytest.approx(.008)
            hpu["z_floor_track1"] = floor
            assert "start:left:z_floor_violation" in check(.005, start=-.001)[0]
            assert "tcp_step_fault" in str(check(-.022, dx=.0773)[0])
            assert "tcp_step_fault" in str(check(-.085)[0])
            # A target just above the floor now falls inside the command margin.
            swing = dict(rot=_rot_y(math.radians(83.5)), delta=_rot_y(math.radians(13)))
            reasons, diag = check(-.00192, start=.0021, **swing)
            assert not reasons and diag["z_corrections"][0]["dz_m"] == pytest.approx(.00082, abs=1e-8)
            st.guardrails.config.strict_z_floor = True
            reasons, diag = check(-.00192, start=.0021, **swing)
            st.guardrails.config.strict_z_floor = False
            assert reasons == ["row=0 u=0.58:left:z_floor_violation"]
            text = str(Track1GuardrailError(reasons[0], diag))
            assert "sample_vs_floor=-" in text and "target_vs_floor=+0.18mm" in text
            # A tilted finger can require more clearance than a safe grasp center.
            tilted = r @ _rot_z(math.radians(-80))
            reasons, diag = check(-.019, rot=tilted)
            assert not reasons and diag["z_corrections"][0]["dz_m"] > 0
            reasons, diag = check(.019, start=.001, rot=tilted)
            assert "start:left:finger_clearance" in reasons
            fail = diag["failure"]
            assert fail["grasp_z_m"][0] >= floor and fail["mount_z_m"][0] >= floor
            assert fail["finger_z_m"][0] < fail["table_z_m"] + .0105
            assert not backend.command_log
        finally:
            st.close()


def test_track1_configured_table_gap_applies_to_lowest_finger():
    from g1_ora.adapters.galbot_g1 import TRACK1_FINGER_SAMPLE_PAD_M, _check_track1_pose_safety, _wbc_grasp_pose
    from g1_ora.hpu_bridge.bridge_server import BridgeSafetyConfig
    from g1_ora.kinematics.frame_align import encode_state20

    # Use the station file, but simulate a bridge where the finger is the limiting point.
    safety = BridgeSafetyConfig(z_table_g1=.750, z_table_sdk_m=.7156, z_margin=.010)
    with start_bridge_in_thread(backend=MockG1Backend(), readonly=True, track="track1", safety=safety) as bridge:
        st = GalbotG1RealStation(hpu_url=bridge.url, readonly=True, track="track1", view=False, settle_s=0.)
        try:
            cfg = st.guardrails.config
            assert st.cfg.z_table_g1 == .75
            assert cfg.z_table_g1 == .7156 and cfg.track1_finger_clearance_m == .010
            rot = _rot_y(math.pi / 2)
            left, right = (np.array([.5, y, .78]) for y in (.27, -.27))
            anchor = encode_state20(left, rot, 0., right, rot, 0., st.delta_t)
            start = [pose_to_mount_xyzw(p, rot) for p in (left, right)]
            chunk = _make_entry_offset_chunk((0., 0., -.04), horizon=1)
            chunk[0, 12] = -.04
            for fixed in (0, 1):
                mask = np.arange(2) == fixed
                goals, packed, safe, warnings, fault, _, _ = st._check_track1_goals(
                    chunk, anchor, *start, speed_f=.25, stationary=mask)
                assert not fault and warnings == ["z_floor_clamp"]
                mounts = packed[0].reshape(2, 8)[:, :7]
                np.testing.assert_array_equal(mounts[fixed], start[fixed])
                arm = 1 - fixed
                p, r = _wbc_grasp_pose(mounts[arm])
                tip = p[2] + np.min(st._finger_envelopes[arm] @ r[2])
                assert tip - cfg.z_table_g1 - TRACK1_FINGER_SAMPLE_PAD_M == pytest.approx(.011)
                np.testing.assert_allclose(goals[0][arm][0], p, atol=1e-8)
                assert safe[0, 10 * arm + 2] == pytest.approx(p[2] - .78, abs=1e-7)
                # The buffer applies to commands. Feedback in the buffer is valid.
                mounts[arm, 2] -= .0005
                assert not _check_track1_pose_safety(*mounts, cfg, st.hpu_info["safety"],
                                                      finger_envelopes=st._finger_envelopes)
                mounts[arm, 2] -= .001
                errors = _check_track1_pose_safety(*mounts, cfg, st.hpu_info["safety"],
                                                   finger_envelopes=st._finger_envelopes)
                assert errors == [("left", "right")[arm] + ":finger_clearance"]
            assert not bridge.server.backend.command_log
        finally:
            st.close()


def test_track1_envelopes_bound_fk_at_unsampled_gripper_widths():
    from g1_ora.kinematics.ik_7dof import G1ArmIK7DoF, G1_HOME_Q16
    from g1_ora.adapters.galbot_g1 import TRACK1_FINGER_SAMPLE_PAD_M

    kin = G1ArmIK7DoF()
    envelopes = kin.finger_envelopes()
    q = G1_HOME_Q16.copy()
    for grip in np.linspace(.005, .995, 100):
        q[[7, 15]] = [grip, 1 - grip]
        q[6], q[14] = grip * 2 - 1, 1 - grip * 2
        for cloud, (p, rot), actual in zip(envelopes, kin.tcp_poses(q), kin.finger_min_z(q)):
            assert p[2] + np.min(cloud @ rot[2]) - TRACK1_FINGER_SAMPLE_PAD_M <= actual
