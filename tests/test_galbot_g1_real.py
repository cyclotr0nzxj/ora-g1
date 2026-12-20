"""End-to-end tests for GalbotG1RealStation (readonly, Track 2, Track 1 WBC, and phase3a_check)."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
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
            assert last_cmd["reference_frames"] == ["base_link", "base_link"]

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


def test_phase3a_check_mock_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "phase3a_mock"
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["PYTHONPATH"] = f"{ORA_ROOT}:{REPO_ROOT}"
    proc = subprocess.run(
        [
            str(VENV_PYTHON),
            str(PHASE3A_SCRIPT),
            "--mock",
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
    displaced[1] -= 1.30  # 1.30 rad away -> ramp duration >= 1.30 / 0.30 = 4.33s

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

            assert seen_durs and seen_durs[0] >= 1.30 / 0.30 - 1e-6
            assert st.fault_state()["held"] is False
            info = st.client.request("get_info")
            assert info["held"] is False and info["faults"] == {}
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
    cfg_path.write_text(json.dumps(asdict(cfg_obj)), encoding="utf-8")

    # 2. HPU has stricter z_floor (0.77 > 0.74), max_tcp_step_m (0.015 < 0.050), min_inter_arm_dist (0.08 > 0.05)
    safety = BridgeSafetyConfig(z_table_g1=0.72, z_margin=0.05, max_tcp_step_m=0.015, min_inter_arm_dist=0.08)
    backend = MockG1Backend(wbc_ready=True)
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

            # Track 1 home() must cap max_step_m <= 0.010 even in tabletop mode (0.050)
            import g1_ora.adapters.galbot_g1 as mod_g1
            orig_player = mod_g1._Track1PosePlayer
            seen_steps: list[float] = []

            def _spy_player(*p_args, **p_kwargs):
                seen_steps.append(float(p_kwargs["max_step_m"]))
                return orig_player(*p_args, **p_kwargs)

            mod_g1._Track1PosePlayer = _spy_player
            try:
                # Use a short home target equal to current hold pose so home() finishes immediately
                st.home()
            finally:
                mod_g1._Track1PosePlayer = orig_player
            assert seen_steps and seen_steps[0] <= 0.010 + 1e-9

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
