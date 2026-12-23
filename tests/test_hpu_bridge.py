"""Tests for Python 3.8 compatibility, framing, readonly lock, and dual-track guardrails of hpu_bridge."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
import struct
import time

import cv2
import numpy as np
import pytest

from g1_ora.hpu_bridge import (
    MAX_FRAME_BYTES,
    BridgeSafetyConfig,
    HpuBridgeClient,
    MockG1Backend,
    ProtocolError,
    parse_hpu_url,
    read_frame,
    start_bridge_in_thread,
    write_frame,
)
from g1_ora.hpu_bridge.backend import DEFAULT_LEFT_ARM_Q, DEFAULT_RIGHT_ARM_Q
from g1_ora.hpu_bridge.bridge_server import ARM14_BOUNDS, LEFT_ARM_BOUNDS, RIGHT_ARM_BOUNDS, HpuBridgeServer

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_DIR = REPO_ROOT / "g1_ora" / "hpu_bridge"
FORBIDDEN_IMPORTS = {
    "websockets",
    "msgpack",
    "cv2",
    "mujoco",
    "mink",
    "yaml",
    "PIL",
    "scipy",
    "torch",
}


def test_hpu_bridge_python38_ast_and_zero_forbidden_imports() -> None:
    py_files = sorted(BRIDGE_DIR.glob("*.py"))
    assert len(py_files) >= 4
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 8))
        # Ensure `from __future__ import annotations` is at the top.
        first_import = next(
            (n for n in tree.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))),
            None,
        )
        assert isinstance(first_import, ast.ImportFrom), f"{path.name}: missing future annotations import"
        assert first_import.module == "__future__"
        assert any(alias.name == "annotations" for alias in first_import.names)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_IMPORTS, f"{path.name}: forbidden import {alias.name}"
                    if top == "g1_ora":
                        assert alias.name.startswith("g1_ora.hpu_bridge"), (
                            f"{path.name}: forbidden internal import {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top = mod.split(".")[0]
                assert top not in FORBIDDEN_IMPORTS, f"{path.name}: forbidden from-import {mod}"
                if top == "g1_ora":
                    assert mod == "g1_ora.hpu_bridge" or mod.startswith("g1_ora.hpu_bridge."), (
                        f"{path.name}: forbidden internal from-import {mod}"
                    )
                # galbot_sdk must only be imported lazily inside GalbotSdkBackend.start(), never top-level.
                if top == "galbot_sdk":
                    assert node not in tree.body, f"{path.name}: top-level galbot_sdk import is forbidden"


def test_parse_hpu_url_variants() -> None:
    assert parse_hpu_url("tcp://192.168.1.88:8780") == ("192.168.1.88", 8780)
    assert parse_hpu_url("hpu://127.0.0.1:9001") == ("127.0.0.1", 9001)
    assert parse_hpu_url("ws://10.0.0.5:8781") == ("10.0.0.5", 8781)
    assert parse_hpu_url("192.168.1.88:8780") == ("192.168.1.88", 8780)
    assert parse_hpu_url("tcp://192.168.1.88") == ("192.168.1.88", 8780)
    with pytest.raises(ValueError):
        parse_hpu_url("")
    with pytest.raises(ValueError):
        parse_hpu_url("http://192.168.1.88:8780")


def test_protocol_frame_limit_and_roundtrip() -> None:
    async def _run() -> None:
        reader = asyncio.StreamReader(limit=MAX_FRAME_BYTES)

        class _MemWriter:
            def __init__(self) -> None:
                self.buf = bytearray()

            def write(self, data: bytes) -> None:
                self.buf.extend(data)

            async def drain(self) -> None:
                pass

        writer = _MemWriter()
        await write_frame(writer, {"op": "test", "x": 1}, [b"abc", b"defg"])  # type: ignore[arg-type]
        reader.feed_data(bytes(writer.buf))
        hdr, blobs = await read_frame(reader)
        assert hdr == {"op": "test", "x": 1, "blobs": [3, 4]}
        assert blobs == [b"abc", b"defg"]

        # Reject oversized frame header.
        bad_reader = asyncio.StreamReader()
        bad_reader.feed_data(struct.pack(">II", MAX_FRAME_BYTES + 1, 10))
        with pytest.raises(ProtocolError):
            await read_frame(bad_reader)

    asyncio.run(_run())


def test_streaming_30fps_and_valid_jpeg_dimensions() -> None:
    with start_bridge_in_thread(readonly=True, track="track2", mock=True, stream_hz=30.0) as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            assert client.connected
            first = client.wait_for_frame(timeout_s=2.0)
            assert first["op"] == "frame"
            assert first["readonly"] is True
            assert first["track"] == "track2"
            assert len(first["blobs"]) == 3
            assert len(first["left_arm"]) == 7
            assert len(first["right_arm"]) == 7
            assert len(first["leg_q"]) == 5
            assert len(first["head_q"]) == 2
            assert len(first["gripper_widths_m"]) == 2
            assert len(first["frame_ts"]) == 3
            assert isinstance(first["recv_ts"], float)

            # Decode all 3 JPEGs with OpenCV and verify exact dimensions.
            expected_shapes = [(992, 1280, 3), (360, 640, 3), (360, 640, 3)]
            decoded = []
            for blob, exp_shape in zip(first["blobs"], expected_shapes):
                arr = np.frombuffer(blob, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                assert img is not None
                assert img.shape == exp_shape
                decoded.append(img)
            # Confirm distinct visual patterns across top / left / right cameras.
            assert not np.array_equal(decoded[1], decoded[2])

            # Allow rolling FPS estimator to gather ~0.5 s of frames.
            t0 = client.last_heartbeat_s
            time.sleep(0.55)
            fps = client.camera_fps()
            assert fps["top"] >= 18.0, f"unexpected top fps: {fps}"
            assert fps["left_wrist"] >= 18.0, f"unexpected left_wrist fps: {fps}"
            assert fps["right_wrist"] >= 18.0, f"unexpected right_wrist fps: {fps}"
            assert client.last_heartbeat_s > t0

            info = client.request("get_info")
            assert info["ok"] is True
            assert info["readonly"] is True
            cal = client.request("get_calibration")
            assert cal["ok"] is True
            assert "top" in cal["calibration"]


def test_readonly_rejects_every_write_op() -> None:
    backend = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend, readonly=True, track="track2") as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            q14 = list(DEFAULT_LEFT_ARM_Q) + list(DEFAULT_RIGHT_ARM_Q)
            poses = [
                [0.42, 0.27, 1.08, 0.0, 0.0, 0.0, 1.0],
                [0.42, -0.27, 1.08, 0.0, 0.0, 0.0, 1.0],
            ]
            checks = [
                client.request("cmd_joints", q14=q14),
                client.request("cmd_joints_batch", points=[q14], times_from_start_s=[0.0]),
                client.request("cmd_ee_wbc", poses_xyzw=poses),
                client.request("cmd_gripper", side="left", width_m=0.04),
                client.request("move_home", q14=q14, speed_rad_s=0.12),
            ]
            for resp in checks:
                assert resp["ok"] is False
                assert "readonly" in resp["error"].lower()
            assert backend.command_log == []


def test_track2_joint_bounds_step_clamp_batch_and_gripper_clamp() -> None:
    backend = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track2") as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            # Verify mirror-asymmetric URDF limits are preserved.
            assert LEFT_ARM_BOUNDS[3] == (-2.567993878, 1.869862177)
            assert RIGHT_ARM_BOUNDS[3] == (-1.869862177, 2.567993878)
            assert LEFT_ARM_BOUNDS[5] == (-0.822664626, 0.735398163)
            assert RIGHT_ARM_BOUNDS[5] == (-0.735398163, 0.822664626)
            assert len(ARM14_BOUNDS) == 14

            # Step clamp: +0.08 rad (> 0.05, <= 0.15) should clamp to +0.05.
            q_base = list(DEFAULT_LEFT_ARM_Q) + list(DEFAULT_RIGHT_ARM_Q)
            q_step = list(q_base)
            q_step[0] += 0.08
            resp = client.request("cmd_joints", q14=q_step)
            assert resp["ok"] is True
            assert "j0:step_clamp" in resp["warnings"]
            assert resp["q14"][0] == pytest.approx(q_base[0] + 0.05, abs=1e-6)

            # Batch trajectory command.
            p0 = list(resp["q14"])
            p1 = list(p0)
            p1[1] += 0.02
            p2 = list(p1)
            p2[1] += 0.02
            bresp = client.request("cmd_joints_batch", points=[p0, p1, p2], times_from_start_s=[0.0, 0.033, 0.066])
            assert bresp["ok"] is True
            assert backend.command_log[-1]["op"] == "set_joint_commands_batch"
            assert len(backend.command_log[-1]["points"]) == 3

            # Gripper clamping (width > 0.085 and effort > 10.0).
            gresp = client.request("cmd_gripper", side="left", width_m=0.12, effort=25.0, velocity_mps=0.5)
            assert gresp["ok"] is True
            assert gresp["width_m"] == pytest.approx(0.085)
            assert gresp["effort"] == pytest.approx(10.0)
            assert gresp["velocity_mps"] == pytest.approx(0.2)
            assert "gripper_width_clamp_max" in gresp["warnings"]
            assert "gripper_effort_clamp_max" in gresp["warnings"]

            gresp2 = client.request("cmd_gripper", side="right", width_m=-0.02, effort=5.0)
            assert gresp2["ok"] is True
            assert gresp2["width_m"] == pytest.approx(0.0)
            assert "gripper_width_clamp_min" in gresp2["warnings"]

            # Mirror-asymmetric bound clamp on left_arm_joint4 near lower bound.
            q_near_lo = list(bresp["points"][-1])
            q_near_lo[3] = -2.56
            assert client.request("cmd_joints", q14=q_near_lo)["ok"] is True
            q_over_lo = list(q_near_lo)
            q_over_lo[3] = -2.60  # below left j4 min -2.56799, step = 0.04 <= 0.05
            cresp = client.request("cmd_joints", q14=q_over_lo)
            assert cresp["ok"] is True
            assert cresp["q14"][3] == pytest.approx(LEFT_ARM_BOUNDS[3][0], abs=1e-9)
            assert "j3:bound_clamp" in cresp["warnings"]

            # Step overflow (> 3x max_joint_step_rad = 0.15) latches fault + holds.
            q_huge = list(cresp["q14"])
            q_huge[0] += 0.30
            fresp = client.request("cmd_joints", q14=q_huge)
            assert fresp["ok"] is False
            assert fresp["held"] is True
            assert "joint_guard" in fresp["faults"]

            # Resume clears fault.
            rresp = client.request("resume")
            assert rresp["ok"] is True
            assert rresp["held"] is False
            assert rresp["faults"] == {}


def test_track1_wbc_ready_flag_and_pose_guardrails() -> None:
    backend = MockG1Backend(wbc_ready=False)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1") as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            st = backend.get_state()
            poses = [
                [0.42, 0.27, 1.08, 0.0, 0.2588, -0.1045, 0.9602],
                [0.42, -0.27, 1.08, 0.0, 0.2588, 0.1045, 0.9602],
            ]
            resp = client.request("cmd_ee_wbc", poses_xyzw=poses)
            assert resp["ok"] is False
            assert "DATA_COLLECTION_MODE" in resp["error"]
            assert "WORKING_MODE" in resp["error"]

            tresp = client.request("set_track", track="track1")
            assert tresp["ok"] is False
            assert "DATA_COLLECTION_MODE" in tresp["error"]

            # Enable wbc_ready -> Track 1 accepts valid EE poses.
            backend.set_wbc_ready(True)
            assert client.request("set_track", track="track1")["ok"] is True
            ok_resp = client.request("cmd_ee_wbc", poses_xyzw=poses)
            assert ok_resp["ok"] is True
            assert backend.command_log[-1]["op"] == "set_end_effector_command"
            assert len(backend.command_log[-1]["poses_xyzw"][0]) == 7

            # Torso BBox violation triggers fault + clear_end_effector_command(hold=True).
            bad_poses = [
                [0.20, 0.05, 1.08, 0.0, 0.0, 0.0, 1.0],
                [0.42, -0.27, 1.08, 0.0, 0.0, 0.0, 1.0],
            ]
            bad_resp = client.request("cmd_ee_wbc", poses_xyzw=bad_poses)
            assert bad_resp["ok"] is False
            assert bad_resp["held"] is True
            assert backend.command_log[-1]["op"] == "clear_end_effector_command"
            assert backend.command_log[-1]["hold"] is True
            assert st["left_arm"]


def test_track1_leg_and_head_drift_triggers_hold_and_latch() -> None:
    backend = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1") as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            # Leg drift > 0.03 rad.
            backend.inject_leg_drift(0.05, index=0)
            time.sleep(0.15)
            st = client.request("get_state")
            assert st["held"] is True
            assert "wbc_torso_head_drift" in st["faults"]
            assert any(
                e["op"] == "clear_end_effector_command" and e["hold"] is True for e in backend.command_log
            )

            # Reset torso and resume.
            backend.clear_command_log()
            backend.reset_torso_head()
            res = client.request("resume")
            assert res["ok"] is True
            assert res["held"] is False
            assert res["faults"] == {}

            # Head drift > 0.03 rad.
            backend.inject_head_drift(0.06, index=1)
            time.sleep(0.15)
            st2 = client.request("get_state")
            assert st2["held"] is True
            assert "wbc_torso_head_drift" in st2["faults"]
            assert any(
                e["op"] == "clear_end_effector_command" and e["hold"] is True for e in backend.command_log
            )


def test_heartbeat_timeout_triggers_hold_and_resume_recovers() -> None:
    # Track 2 heartbeat timeout.
    backend2 = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend2, readonly=False, track="track2") as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0, heartbeat_interval_s=0.0) as client:
            q14 = list(DEFAULT_LEFT_ARM_Q) + list(DEFAULT_RIGHT_ARM_Q)
            assert client.request("cmd_joints", q14=q14)["ok"] is True
            before_count = len(backend2.command_log)
            time.sleep(0.30)
            assert bridge.server.held is True
            assert "heartbeat_timeout" in bridge.server.faults
            # Watchdog should have emitted hold q_meas command.
            assert len(backend2.command_log) > before_count
            assert backend2.command_log[-1]["op"] == "set_joint_commands"

            # Subsequent write rejected while latched.
            blocked = client.request("cmd_joints", q14=q14)
            assert blocked["ok"] is False
            assert blocked["held"] is True

            # Resume recovers.
            assert client.request("resume")["ok"] is True
            assert client.request("cmd_joints", q14=q14)["ok"] is True

    # Track 1 heartbeat timeout -> clear_end_effector_command(hold=True).
    backend1 = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend1, readonly=False, track="track1") as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0, heartbeat_interval_s=0.0) as client:
            poses = [
                [0.42, 0.27, 1.08, 0.0, 0.2588, -0.1045, 0.9602],
                [0.42, -0.27, 1.08, 0.0, 0.2588, 0.1045, 0.9602],
            ]
            assert client.request("cmd_ee_wbc", poses_xyzw=poses)["ok"] is True
            time.sleep(0.30)
            assert bridge.server.held is True
            assert "heartbeat_timeout" in bridge.server.faults
            assert backend1.command_log[-1]["op"] == "clear_end_effector_command"
            assert backend1.command_log[-1]["hold"] is True


def test_safety_config_from_json_file(tmp_path: Path) -> None:
    cfg_path = tmp_path / "station.json"
    cfg_path.write_text(
        json.dumps(
            {
                "z_table_g1": 0.75,
                "guardrails": {"z_margin": 0.04, "max_joint_step_rad": 0.06, "heartbeat_timeout_s": 0.2},
                "track1_wbc": {"leg_drift_fault_rad": 0.025, "head_drift_fault_rad": 0.025},
            }
        ),
        encoding="utf-8",
    )
    cfg = BridgeSafetyConfig.from_json_file(str(cfg_path))
    assert cfg.z_table_g1 == pytest.approx(0.75)
    assert cfg.z_floor == pytest.approx(0.79)
    assert cfg.max_joint_step_rad == pytest.approx(0.06)
    assert cfg.heartbeat_timeout_s == pytest.approx(0.2)
    assert cfg.wbc_leg_drift_rad == pytest.approx(0.025)


def test_galbot_sdk_backend_trajectory_point_field_name() -> None:
    from g1_ora.hpu_bridge.backend import GalbotSdkBackend

    captured = {}

    class _FakeJointCommand:
        __slots__ = ("position",)

    class _FakeTrajectoryPoint:
        __slots__ = ("joint_command_vec", "time_from_start_second")

    class _FakeTrajectory:
        __slots__ = ("joint_groups", "points")

    class _FakeRobot:
        def set_joint_commands_batch(self, traj: _FakeTrajectory) -> str:
            captured["traj"] = traj
            return "SUCCESS"

    backend = GalbotSdkBackend()
    backend._robot = _FakeRobot()
    backend._sdk = {
        "JointCommand": _FakeJointCommand,
        "TrajectoryPoint": _FakeTrajectoryPoint,
        "Trajectory": _FakeTrajectory,
    }
    q0 = [0.0] * 14
    q1 = [0.01] * 14
    res = backend.set_joint_commands_batch([q0, q1], [0.0, 0.033])
    assert res["status"] == "SUCCESS"
    traj = captured["traj"]
    assert traj.joint_groups == ["left_arm", "right_arm"]
    assert len(traj.points) == 2
    assert traj.points[0].time_from_start_second == pytest.approx(0.0)
    assert traj.points[1].time_from_start_second == pytest.approx(0.033)
    assert len(traj.points[1].joint_command_vec) == 14
    assert traj.points[1].joint_command_vec[0].position == pytest.approx(0.01)


def test_galbot_sdk_backend_init_uses_set_and_camera_dedups(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from g1_ora.hpu_bridge.backend import GalbotSdkBackend

    captured: dict = {}

    class _SensorType:
        HEAD_LEFT_CAMERA = "head_left"
        LEFT_ARM_CAMERA = "left_arm"
        RIGHT_ARM_CAMERA = "right_arm"

    class _RgbOutputFormat:
        JPEG = "jpeg"

    class _FakeRobot:
        def __init__(self):
            self.device_info_calls = 0

        def init(self, enable_sensor_set):
            captured["sensors"] = enable_sensor_set
            return True

        def get_device_information(self):
            self.device_info_calls += 1
            return {"model": "G1", "serial_number": "MOCK123"}

        def get_bms_information(self):
            return {"battery_level": 95.0}

        def get_rgb_data(self, sensor, fmt, once=True):
            assert once is False
            return {"header": {"timestamp_ns": 100}, "data": b"\xff\xd8\xff\xd9"}

    fake_mod = types.ModuleType("galbot_sdk.g1")
    fake_mod.ControlStatus = object
    fake_mod.G1JointGroup = object
    fake_mod.GalbotRobot = _FakeRobot
    fake_mod.JointCommand = object
    fake_mod.RgbOutputFormat = _RgbOutputFormat
    fake_mod.SensorType = _SensorType
    fake_mod.Trajectory = object
    fake_mod.TrajectoryPoint = object

    fake_pkg = types.ModuleType("galbot_sdk")
    fake_pkg.g1 = fake_mod
    monkeypatch.setitem(sys.modules, "galbot_sdk", fake_pkg)
    monkeypatch.setitem(sys.modules, "galbot_sdk.g1", fake_mod)

    backend = GalbotSdkBackend(camera_poll_sleep_s=0.005)
    backend.start()
    try:
        assert isinstance(captured["sensors"], set)
        assert captured["sensors"] == {"head_left", "left_arm", "right_arm"}
        time.sleep(0.03)
        jpegs1, ts1 = backend.get_latest_cameras()
        assert all(j == b"\xff\xd8\xff\xd9" for j in jpegs1)
        assert all(t > 0.0 for t in ts1)
        time.sleep(0.04)
        _, ts2 = backend.get_latest_cameras()
        # Same header timestamp_ns -> timestamps must not advance on cached polls.
        assert ts2 == ts1
        # get_device_information() must be cached once during start().
        info1 = backend.get_info()
        info2 = backend.get_info()
        assert info1["device"]["serial_number"] == "MOCK123"
        assert info2["device"]["serial_number"] == "MOCK123"
        assert backend._robot.device_info_calls == 1
    finally:
        backend.close()


def test_state_stream_60hz_decoupled_from_frames() -> None:
    backend = MockG1Backend(wbc_ready=True, fps=30.0)
    with start_bridge_in_thread(backend=backend, readonly=True, stream_hz=20.0, state_hz=60.0) as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            client.wait_for_frame(timeout_s=3.0)
            saw_state_op = False
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                st = client.latest_state()
                if st is not None and st.get("op") == "state":
                    assert "blobs" not in st
                    assert len(st["left_arm"]) == 7
                    assert len(st["leg_q"]) == 5
                    saw_state_op = True
                    break
                time.sleep(0.005)
            assert saw_state_op is True


def test_track1_mount_to_grasp_z_floor_and_reach_slack() -> None:
    from g1_ora.hpu_bridge.bridge_server import _apply_safety_overrides, _build_arg_parser, _mount_pose_to_grasp_pos

    # z_table=0.72, z_margin=0.05 -> z_floor=0.77.
    # Pitch +90 deg around +Y maps local +X (0.17246 m mount->grasp offset) to world -Z!
    q_down = [0.0, float(np.sqrt(0.5)), 0.0, float(np.sqrt(0.5))]
    safety = BridgeSafetyConfig(z_table_g1=0.72, z_margin=0.05, max_tcp_step_m=0.05)
    backend = MockG1Backend(wbc_ready=True)
    # Seed previous mount poses near target so step clamp doesn't trigger.
    with backend._lock:
        backend._lee_pose = [0.35, 0.30, 0.88] + q_down
        backend._ree_pose = [0.35, -0.30, 0.88] + q_down
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1", safety=safety) as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            # 1. Downward-pointing gripper: mount.z = 0.88 > 0.77, but grasp.z = 0.88 - 0.17246 = 0.70754 < 0.77!
            #    Must clamp mount.z upward so grasp.z >= 0.77.
            poses_low_tip = [
                [0.35, 0.30, 0.88] + q_down,
                [0.35, -0.30, 0.88] + q_down,
            ]
            resp = client.request("cmd_ee_wbc", poses_xyzw=poses_low_tip)
            assert resp["ok"] is True
            assert "left:z_floor_clamp" in resp["warnings"]
            assert "right:z_floor_clamp" in resp["warnings"]
            grasp_l = _mount_pose_to_grasp_pos(resp["poses_xyzw"][0], safety.mount_to_grasp_offset)
            grasp_r = _mount_pose_to_grasp_pos(resp["poses_xyzw"][1], safety.mount_to_grasp_offset)
            assert grasp_l[2] == pytest.approx(safety.z_floor, abs=1e-6)
            assert grasp_r[2] == pytest.approx(safety.z_floor, abs=1e-6)

            # 2. Forward-facing gripper near workspace_x_min: mount.x=0.16 (< 0.22), |y|=0.30 (>= torso_y_abs=0.24),
            #    grasp.x = 0.16 + 0.17246 = 0.33246 (>= 0.22). Must be ACCEPTED (no false workspace fault).
            q_fwd = [0.0, 0.0, 0.0, 1.0]
            with backend._lock:
                backend._lee_pose = [0.16, 0.30, 1.00] + q_fwd
                backend._ree_pose = [0.16, -0.30, 1.00] + q_fwd
            client.request("resume")
            poses_slack = [
                [0.16, 0.30, 1.00] + q_fwd,
                [0.16, -0.30, 1.00] + q_fwd,
            ]
            resp2 = client.request("cmd_ee_wbc", poses_xyzw=poses_slack)
            assert resp2["ok"] is True, f"Expected mount slack acceptance, got {resp2}"

            # 3. Torso chest intrusion by mount OR grasp must still be rejected.
            poses_chest = [
                [0.20, 0.05, 1.00] + q_fwd,
                [0.40, -0.30, 1.00] + q_fwd,
            ]
            resp3 = client.request("cmd_ee_wbc", poses_xyzw=poses_chest)
            assert resp3["ok"] is False
            assert resp3["held"] is True

    # 4. Verify CLI safety override parser & validation.
    parser = _build_arg_parser()
    args = parser.parse_args(
        ["--z-margin", "0.020", "--max-tcp-step-m", "0.040", "--max-joint-step-rad", "0.10", "--min-inter-arm-dist", "0.05"]
    )
    cfg = _apply_safety_overrides(BridgeSafetyConfig(), args)
    assert cfg.z_margin == pytest.approx(0.020)
    assert cfg.max_tcp_step_m == pytest.approx(0.040)
    assert cfg.max_joint_step_rad == pytest.approx(0.10)
    assert cfg.min_inter_arm_dist == pytest.approx(0.05)

    bad_args = parser.parse_args(["--z-margin", "0.001"])
    with pytest.raises(ValueError, match="z-margin"):
        _apply_safety_overrides(BridgeSafetyConfig(), bad_args)
    bad_iad = parser.parse_args(["--min-inter-arm-dist", "0.01"])
    with pytest.raises(ValueError, match="min-inter-arm-dist"):
        _apply_safety_overrides(BridgeSafetyConfig(), bad_iad)


def test_enable_wrist_depth_opt_in_default_false_and_capture_rgbd(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    from g1_ora.hpu_bridge.bridge_server import _DepthEnabledGalbotSdkBackend, _build_arg_parser

    # 1. Default CLI flag must be False (zero impact on live Track 2 bridge).
    parser = _build_arg_parser()
    assert parser.parse_args([]).enable_wrist_depth is False
    assert parser.parse_args(["--enable-wrist-depth"]).enable_wrist_depth is True

    # 2. Default server rejects capture_rgbd cleanly.
    with start_bridge_in_thread(readonly=True, track="track2", mock=True) as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            info = client.request("get_info")
            assert info["enable_wrist_depth"] is False
            resp = client.request("capture_rgbd", side="left")
            assert resp["ok"] is False
            assert "enable-wrist-depth" in resp["error"]

    # 3. Opt-in server returns valid RGB JPEG + raw 16UC1 depth bytes on MockG1Backend.
    with start_bridge_in_thread(readonly=True, track="track2", mock=True, enable_wrist_depth=True) as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            info = client.request("get_info")
            assert info["enable_wrist_depth"] is True
            for side in ("left", "right"):
                resp = client.request("capture_rgbd", side=side)
                assert resp["ok"] is True
                assert resp["side"] == side
                assert resp["width"] == 640
                assert resp["height"] == 360
                assert resp["format"] == "16UC1"
                assert resp["depth_scale"] == pytest.approx(1000.0)
                assert resp["depth_encoding"] == "zlib+base64"
                import base64
                import zlib

                rgb_bytes = base64.b64decode(resp["rgb_jpeg_b64"])
                depth_bytes = zlib.decompress(base64.b64decode(resp["depth_b64"]))
                img = cv2.imdecode(np.frombuffer(rgb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                assert img is not None and img.shape == (360, 640, 3)
                assert len(depth_bytes) == 640 * 360 * 2
                depth_u16 = np.frombuffer(depth_bytes, dtype="<u2").reshape(360, 640)
                depth_m = depth_u16.astype(np.float32) / resp["depth_scale"]
                assert 0.19 <= float(depth_m.min()) <= 0.25
                assert 0.40 <= float(depth_m.max()) <= 0.50
            bad = client.request("capture_rgbd", side="middle")
            assert bad["ok"] is False

    # 4. _DepthEnabledGalbotSdkBackend initializes LEFT/RIGHT_ARM_DEPTH_CAMERA and reads example4 schema.
    captured: dict = {}

    class _SensorType:
        HEAD_LEFT_CAMERA = "head_left"
        LEFT_ARM_CAMERA = "left_arm"
        RIGHT_ARM_CAMERA = "right_arm"
        LEFT_ARM_DEPTH_CAMERA = "left_arm_depth"
        RIGHT_ARM_DEPTH_CAMERA = "right_arm_depth"

    class _RgbOutputFormat:
        JPEG = "jpeg"

    class _FakeRobot:
        def init(self, enable_sensor_set):
            captured["sensors"] = enable_sensor_set
            return True

        def get_device_information(self):
            return {"model": "G1"}

        def get_rgb_data(self, sensor, fmt, once=True):
            assert once is False
            return {"header": {"timestamp_ns": 1234}, "data": b"\xff\xd8\xff\xd9"}

        def get_depth_data(self, sensor):
            captured["depth_sensor"] = sensor
            arr = np.full((360, 640), 250, dtype="<u2")
            return {
                "header": {"timestamp_ns": 1235},
                "format": "16UC1",
                "width": 640,
                "height": 360,
                "depth_scale": 1000.0,
                "data": arr.tobytes(),
            }

        def get_camera_intrinsic(self, sensor):
            return {"width": 640, "height": 360, "K": [326.0, 0.0, 320.0, 0.0, 326.0, 180.0, 0.0, 0.0, 1.0]}

        def get_sensor_extrinsic(self, sensor, ref):
            return [[0.3, 0.3, 1.1, 0.0, 0.0, 0.0, 1.0], 1235]

    fake_mod = types.ModuleType("galbot_sdk.g1")
    fake_mod.ControlStatus = object
    fake_mod.G1JointGroup = object
    fake_mod.GalbotRobot = _FakeRobot
    fake_mod.JointCommand = object
    fake_mod.RgbOutputFormat = _RgbOutputFormat
    fake_mod.SensorType = _SensorType
    fake_mod.Trajectory = object
    fake_mod.TrajectoryPoint = object
    fake_pkg = types.ModuleType("galbot_sdk")
    fake_pkg.g1 = fake_mod
    monkeypatch.setitem(sys.modules, "galbot_sdk", fake_pkg)
    monkeypatch.setitem(sys.modules, "galbot_sdk.g1", fake_mod)

    backend = _DepthEnabledGalbotSdkBackend(camera_poll_sleep_s=0.01)
    backend.start()
    try:
        assert "left_arm_depth" in captured["sensors"]
        assert "right_arm_depth" in captured["sensors"]
        rgbd = backend.get_rgbd("left")
        assert captured["depth_sensor"] == "left_arm_depth"
        assert rgbd["width"] == 640 and rgbd["height"] == 360
        assert rgbd["format"] == "16UC1"
        assert rgbd["depth_scale"] == pytest.approx(1000.0)
        assert len(rgbd["depth_bytes"]) == 640 * 360 * 2
        assert rgbd["rgb_jpeg"] == b"\xff\xd8\xff\xd9"
    finally:
        backend.close()






@pytest.mark.parametrize("op,method,extra", [
    ("cmd_joints", "set_joint_commands", {}),
    ("cmd_joints_batch", "set_joint_commands_batch", {}),
    ("cmd_gripper", "set_gripper_command", {"side": "left", "width_m": .04}),
])
def test_non_success_sdk_status_latches_before_next_write(op, method, extra):
    backend = MockG1Backend()
    bridge = HpuBridgeServer(backend=backend, readonly=False)
    state = backend.get_state()
    q14 = state["left_arm"] + state["right_arm"]
    payload = {"q14": q14, "points": [q14], **extra}
    calls = []

    def fail(*args, **kwargs):
        calls.append(args)
        return {"status": "FAULT"}

    setattr(backend, method, fail)

    async def verify():
        first = await bridge._dispatch(op, payload, object())
        assert first["ok"] is False and first["held"]
        assert "sdk_" + op in first["faults"]
        n = len(calls)
        again = await bridge._dispatch(op, payload, object())
        assert not again["ok"] and len(calls) == n
        assert not (await bridge._dispatch("resume", {}, object()))["ok"]

    asyncio.run(verify())


def test_track1_z_table_sdk_isolation_and_dynamic_set_track(tmp_path: Path) -> None:
    from g1_ora.config.loader import load_station_config
    from g1_ora.hpu_bridge.bridge_server import _mount_pose_to_grasp_pos

    # 1. Production config keeps shared z_table_g1=0.750 & delta_t, adds independent track1 z_table_sdk_m=0.7156
    real_cfg = load_station_config()
    assert real_cfg.z_table_g1 == pytest.approx(0.75)
    assert real_cfg.delta_t == [-0.1, 0.0, 0.03]
    assert real_cfg.track1_wbc.z_table_sdk_m == pytest.approx(0.7156)

    # Invalid values rejected by both BridgeSafetyConfig and StationConfig loader
    for bad in (True, "0.7156", 0.05, 1.8):
        bad_path = tmp_path / "bad_sdk_z.json"
        bad_path.write_text(
            json.dumps({
                "z_table_g1": 0.75,
                "track1_wbc": {"z_table_sdk_m": bad},
            }),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="z_table_sdk_m"):
            BridgeSafetyConfig.from_json_file(str(bad_path))
        with pytest.raises(ValueError, match="z_table_sdk_m"):
            load_station_config(bad_path)

    # 2. Bridge dynamic switching: track2 -> track1 -> track2
    cfg_path = tmp_path / "iso_station.json"
    cfg_path.write_text(
        json.dumps({
            "z_table_g1": 0.75,
            "guardrails": {"z_margin": 0.05, "max_tcp_step_m": 0.05},
            "track1_wbc": {"z_table_sdk_m": 0.7156},
        }),
        encoding="utf-8",
    )
    safety = BridgeSafetyConfig.from_json_file(str(cfg_path))
    assert safety.z_table_g1 == pytest.approx(0.75)
    assert safety.z_table_sdk_m == pytest.approx(0.7156)
    assert safety.z_floor == pytest.approx(0.800)
    assert safety.z_floor_for_track("track1") == pytest.approx(0.7656)
    assert safety.z_floor_for_track("track2") == pytest.approx(0.800)

    q_down = [0.0, float(np.sqrt(0.5)), 0.0, float(np.sqrt(0.5))]
    offset_x = float(safety.mount_to_grasp_offset[0])
    backend = MockG1Backend(wbc_ready=True)
    with backend._lock:
        backend._lee_pose = [0.35, 0.30, 0.768 + offset_x] + q_down
        backend._ree_pose = [0.35, -0.30, 0.768 + offset_x] + q_down

    with start_bridge_in_thread(backend=backend, readonly=False, track="track2", safety=safety) as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            info_t2 = client.request("get_info")
            assert info_t2["track"] == "track2"
            assert info_t2["safety"]["z_floor"] == pytest.approx(0.800)
            assert info_t2["safety"]["z_floor_track1"] == pytest.approx(0.7656)
            assert info_t2["safety"]["z_floor_track2"] == pytest.approx(0.800)

            sw_t1 = client.request("set_track", track="track1")
            assert sw_t1["ok"] is True
            assert sw_t1["safety"]["z_floor"] == pytest.approx(0.7656)
            assert client.request("get_info")["safety"]["z_floor"] == pytest.approx(0.7656)

            # grasp_z = 0.768 m >= 0.7656 m (even though < 0.800 m): ACCEPTED with 0 warnings
            resp_ok = client.request(
                "cmd_ee_wbc",
                poses_xyzw=[
                    [0.35, 0.30, 0.768 + offset_x] + q_down,
                    [0.35, -0.30, 0.768 + offset_x] + q_down,
                ],
            )
            assert resp_ok["ok"] is True
            assert resp_ok["warnings"] == []

            # grasp_z = 0.760 m < 0.7656 m: clamped precisely to 0.7656 m
            resp_clamped = client.request(
                "cmd_ee_wbc",
                poses_xyzw=[
                    [0.35, 0.30, 0.760 + offset_x] + q_down,
                    [0.35, -0.30, 0.760 + offset_x] + q_down,
                ],
            )
            assert resp_clamped["ok"] is True
            assert "left:z_floor_clamp" in resp_clamped["warnings"]
            assert "right:z_floor_clamp" in resp_clamped["warnings"]
            gl = _mount_pose_to_grasp_pos(resp_clamped["poses_xyzw"][0], safety.mount_to_grasp_offset)
            gr = _mount_pose_to_grasp_pos(resp_clamped["poses_xyzw"][1], safety.mount_to_grasp_offset)
            assert gl[2] == pytest.approx(0.7656, abs=1e-6)
            assert gr[2] == pytest.approx(0.7656, abs=1e-6)

            # Switch back to track2 -> z_floor returns to 0.800 m
            sw_t2 = client.request("set_track", track="track2")
            assert sw_t2["ok"] is True
            assert sw_t2["safety"]["z_floor"] == pytest.approx(0.800)
            assert client.request("get_info")["safety"]["z_floor"] == pytest.approx(0.800)


def test_staged_move_home_clamps_recovers_and_suppresses_watchdogs() -> None:
    from g1_ora.hpu_bridge.backend import W_MAX_M
    from g1_ora.hpu_bridge.bridge_server import (
        HEAD_BOUNDS,
        LEG_BOUNDS,
        MOVE_HOME_ARM_SPEED_HARD_CAP,
        MOVE_HOME_LEG_HEAD_SPEED_HARD_CAP,
    )

    class SlowMockBackend(MockG1Backend):
        def __init__(self, delay_s: float = 0.0) -> None:
            super().__init__(wbc_ready=True)
            self.delay_s = delay_s

        def set_group_positions(self, group, positions, speed_rad_s=0.08, timeout_s=20.0, is_blocking=True):
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            return super().set_group_positions(group, positions, speed_rad_s, timeout_s, is_blocking)

    # 1. Staged move_home clamps leg/head/arm/speeds, skips small leg/head drift, and opens grippers.
    backend = SlowMockBackend(delay_s=0.0)
    with backend._lock:
        backend._leg_q = [0.75, 2.0, 1.2, 0.0, 0.0]
        backend._head_q = [0.0, 0.36]  # within 0.02 of [0.0, 0.3624] -> skipped
        backend._gripper_widths_m = [0.01, 0.02]
    safety = BridgeSafetyConfig(move_home_max_speed_rad_s=0.30, heartbeat_timeout_s=0.08)
    with start_bridge_in_thread(backend=backend, readonly=False, track="track1", safety=safety) as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0) as client:
            raw_leg = [0.99, 2.18, 1.28, 0.0, 0.0]  # leg0 > 0.93 -> clamped
            raw_head = [0.0, 0.3624]
            raw_q14 = list(DEFAULT_LEFT_ARM_Q) + list(DEFAULT_RIGHT_ARM_Q)
            raw_q14[0] = -4.0  # clamped to LEFT_ARM_BOUNDS[0][0]
            resp = client.request(
                "move_home",
                q14=raw_q14,
                leg_q=raw_leg,
                head_q=raw_head,
                speed_rad_s=0.25,  # > 0.15 hard cap
                leg_head_speed_rad_s=0.20,  # > 0.08 hard cap
                open_grippers=True,
                arm_order=["left_arm", "right_arm"],
            )
            assert resp["ok"] is True
            assert resp["speed_rad_s"] == pytest.approx(MOVE_HOME_ARM_SPEED_HARD_CAP)
            assert resp["leg_head_speed_rad_s"] == pytest.approx(MOVE_HOME_LEG_HEAD_SPEED_HARD_CAP)
            assert resp["leg_q"][0] == pytest.approx(LEG_BOUNDS[0][1])
            assert resp["q14"][0] == pytest.approx(LEFT_ARM_BOUNDS[0][0])
            assert "leg0:bound_clamp" in resp["warnings"]
            assert "j0:bound_clamp" in resp["warnings"]
            assert "speed_clamp" in resp["warnings"]
            assert "leg_head_speed_clamp" in resp["warnings"]
            assert "clear_end_effector_command" in [r["op"] for r in backend.command_log]
            grp_calls = [r for r in backend.command_log if r["op"] == "set_group_positions"]
            assert [r["group"] for r in grp_calls] == ["leg", "left_arm", "right_arm"]
            st = backend.get_state()
            assert st["gripper_widths_m"] == pytest.approx([W_MAX_M, W_MAX_M])
            assert st["leg_q"][0] == pytest.approx(LEG_BOUNDS[0][1])

            # Out-of-bounds head_q clamping
            backend.clear_command_log()
            resp2 = client.request(
                "move_home",
                q14=list(DEFAULT_LEFT_ARM_Q) + list(DEFAULT_RIGHT_ARM_Q),
                head_q=[2.0, -1.0],
            )
            assert resp2["ok"] is True
            assert resp2["head_q"] == pytest.approx([HEAD_BOUNDS[0][1], HEAD_BOUNDS[1][0]])
            assert "head0:bound_clamp" in resp2["warnings"]
            assert "head1:bound_clamp" in resp2["warnings"]

            # 2. Recover from wbc_torso_head_drift via allow_recovery=True.
            backend.inject_leg_drift(0.08, index=0)
            deadline = time.monotonic() + 1.0
            while "wbc_torso_head_drift" not in bridge.server.faults:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert bridge.server.held is True
            # Without allow_recovery, move_home is still rejected.
            rej = client.request("move_home", q14=list(DEFAULT_LEFT_ARM_Q) + list(DEFAULT_RIGHT_ARM_Q))
            assert rej["ok"] is False
            # With allow_recovery=True, staged move_home resets leg, re-latches refs, clears faults & held.
            rec = client.request(
                "move_home",
                q14=list(DEFAULT_LEFT_ARM_Q) + list(DEFAULT_RIGHT_ARM_Q),
                leg_q=[0.90, 2.18, 1.28, 0.0, 0.0],
                head_q=[0.0, 0.3624],
                open_grippers=True,
                allow_recovery=True,
            )
            assert rec["ok"] is True
            assert bridge.server.held is False
            assert bridge.server.faults == {}
            assert bridge.server._leg_ref == pytest.approx([0.90, 2.18, 1.28, 0.0, 0.0])

            # 3. Fatal SDK / hold_error faults MUST still block move_home even with allow_recovery=True.
            bridge.server._held = True
            bridge.server._faults["sdk_move_error"] = "controller fault"
            blocked = client.request(
                "move_home",
                q14=list(DEFAULT_LEFT_ARM_Q) + list(DEFAULT_RIGHT_ARM_Q),
                allow_recovery=True,
            )
            assert blocked["ok"] is False
            assert "held/faulted" in blocked["error"]
            bridge.server._faults.clear()
            bridge.server._held = False

    # 4. Slow blocking move_home must NOT trip heartbeat_timeout or wbc_torso_head_drift mid-execution.
    slow_backend = SlowMockBackend(delay_s=0.12)
    with slow_backend._lock:
        slow_backend._leg_q = [0.75, 2.0, 1.2, 0.0, 0.0]
    with start_bridge_in_thread(
        backend=slow_backend,
        readonly=False,
        track="track1",
        safety=BridgeSafetyConfig(heartbeat_timeout_s=0.05),
    ) as bridge:
        with HpuBridgeClient(bridge.url, timeout_s=3.0, heartbeat_interval_s=0.0) as client:
            slow_resp = client.request(
                "move_home",
                timeout_s=5.0,
                q14=list(DEFAULT_LEFT_ARM_Q) + list(DEFAULT_RIGHT_ARM_Q),
                leg_q=[0.90, 2.18, 1.28, 0.0, 0.0],
                head_q=[0.0, 0.3624],
                open_grippers=True,
            )
            assert slow_resp["ok"] is True
            assert bridge.server.held is False
            assert bridge.server.faults == {}
