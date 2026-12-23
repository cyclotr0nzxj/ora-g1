"""Standalone Python 3.8 HPU Bridge Server for Galbot G1.

Strict Python 3.8.10 compatibility: uses only stdlib + numpy (plus lazy
``galbot_sdk`` via ``GalbotSdkBackend.start()`` when ``--mock`` is not set).

Default mode is ``--readonly``: ALL write RPC ops are physically rejected
before touching the backend.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import dataclass, field
import json
import math
import signal
import threading
import time
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple
import zlib

import numpy as np

from g1_ora.hpu_bridge.backend import (
    CAMERA_KEYS,
    DEFAULT_LEFT_ARM_Q,
    DEFAULT_RIGHT_ARM_Q,
    W_MAX_M,
    GalbotSdkBackend,
    MockG1Backend,
    RobotHardwareBackend,
    _extract_jpeg_bytes,
    _normalize_gripper_ee,
    _to_jsonable,
)
from g1_ora.hpu_bridge.protocol import (
    DEFAULT_PORT,
    MAX_FRAME_BYTES,
    ProtocolError,
    read_frame,
    set_tcp_nodelay,
    write_frame,
)

# Exact URDF bounds from galbot_one_golf_fixed_base.urdf (mirror-asymmetric j4/j6).
LEFT_ARM_BOUNDS: Tuple[Tuple[float, float], ...] = (
    (-3.00432619, 3.00432619),
    (-1.608062789, 1.608062789),
    (-2.916972222, 2.916972222),
    (-2.567993878, 1.869862177),
    (-2.916972222, 2.916972222),
    (-0.822664626, 0.735398163),
    (-1.538202778, 1.538202778),
)

RIGHT_ARM_BOUNDS: Tuple[Tuple[float, float], ...] = (
    (-3.00432619, 3.00432619),
    (-1.608062789, 1.608062789),
    (-2.916972222, 2.916972222),
    (-1.869862177, 2.567993878),
    (-2.916972222, 2.916972222),
    (-0.735398163, 0.822664626),
    (-1.538202778, 1.538202778),
)

ARM14_BOUNDS: Tuple[Tuple[float, float], ...] = LEFT_ARM_BOUNDS + RIGHT_ARM_BOUNDS

# Conservative leg/head bounds matching scripts/g1_pose_helper.py.
LEG_BOUNDS: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.93),
    (0.0, 2.55),
    (0.0, 2.30),
    (-1.55, 1.55),
    (-0.15, 0.15),
)

HEAD_BOUNDS: Tuple[Tuple[float, float], ...] = (
    (-1.50, 1.50),
    (-0.21, 0.49),
)

MOVE_HOME_ARM_SPEED_HARD_CAP: float = 0.15
MOVE_HOME_LEG_HEAD_SPEED_HARD_CAP: float = 0.08
MOVE_HOME_LEG_HEAD_SKIP_EPS_RAD: float = 0.02

RECOVERABLE_HOME_FAULTS: FrozenSet[str] = frozenset(
    ("wbc_torso_head_drift", "heartbeat_timeout", "cartesian_guard", "joint_guard")
)

VALID_MOVE_HOME_ARM_ORDERS: FrozenSet[Tuple[str, ...]] = frozenset(
    (
        ("both",),
        ("left_arm", "right_arm"),
        ("right_arm", "left_arm"),
        ("left_arm",),
        ("right_arm",),
    )
)

WRITE_OPS: FrozenSet[str] = frozenset(
    ("cmd_joints", "cmd_joints_batch", "cmd_ee_wbc", "cmd_gripper", "move_home")
)

MOUNT_TO_TCP_OFFSET_X: float = 0.14646
DEFAULT_TCP_TO_GRASP_OFFSET: Tuple[float, float, float] = (0.026, 0.0, 0.0)

VALID_TRACKS: FrozenSet[str] = frozenset(("track1", "track2"))

_WBC_MISSING_MSG = (
    "Track 1 WBC unavailable: get_wbc_end_effector_poses() returned empty poses "
    "(XCU is likely in DATA_COLLECTION_MODE; switch XCU to WORKING_MODE to start MPS/WBC)"
)


@dataclass
class BridgeSafetyConfig:
    """Independent server-side safety guardrails enforced when control is enabled."""

    z_table_g1: float = 0.72
    z_table_sdk_m: Optional[float] = None
    z_margin: float = 0.050
    strict_z_floor: bool = False
    torso_x_max: float = 0.25
    torso_y_abs: float = 0.24
    workspace_x_min: float = 0.22
    workspace_x_max: float = 0.78
    workspace_y_abs: float = 0.58
    workspace_z_max: float = 1.35
    min_inter_arm_dist: float = 0.08
    max_tcp_step_m: float = 0.015
    max_joint_step_rad: float = 0.05
    fault_trip_multiplier: float = 3.0
    heartbeat_timeout_s: float = 0.15
    gripper_width_min_m: float = 0.0
    gripper_width_max_m: float = 0.085
    gripper_velocity_min_mps: float = 0.001
    gripper_velocity_max_mps: float = 0.2
    gripper_effort_max: float = 10.0
    move_home_max_speed_rad_s: float = 0.30
    wbc_leg_drift_rad: float = 0.03
    wbc_head_drift_rad: float = 0.03
    ee_frames: Tuple[str, str] = (
        "left_arm_end_effector_mount_link",
        "right_arm_end_effector_mount_link",
    )
    reference_frames: Tuple[str, str] = ("world", "world")
    mount_to_grasp_offset: Tuple[float, float, float] = (
        MOUNT_TO_TCP_OFFSET_X + DEFAULT_TCP_TO_GRASP_OFFSET[0],
        DEFAULT_TCP_TO_GRASP_OFFSET[1],
        DEFAULT_TCP_TO_GRASP_OFFSET[2],
    )
    mount_workspace_x_slack_m: float = 0.18
    extra_note: str = field(default="", repr=False)

    @property
    def z_floor(self) -> float:
        return float(self.z_table_g1 + self.z_margin)

    def z_table_for_track(self, track: str) -> float:
        if track == "track1" and self.z_table_sdk_m is not None:
            return float(self.z_table_sdk_m)
        return float(self.z_table_g1)

    def z_floor_for_track(self, track: str) -> float:
        return float(self.z_table_for_track(track) + self.z_margin)

    def to_dict(self, track: str = "track2") -> Dict[str, Any]:
        return {
            "z_table_g1": self.z_table_g1,
            "z_table_sdk_m": self.z_table_sdk_m,
            "z_margin": self.z_margin,
            "strict_z_floor": self.strict_z_floor,
            "z_floor": self.z_floor_for_track(track),
            "z_floor_track1": self.z_floor_for_track("track1"),
            "z_floor_track2": self.z_floor_for_track("track2"),
            "torso_x_max": self.torso_x_max,
            "torso_y_abs": self.torso_y_abs,
            "workspace_x_min": self.workspace_x_min,
            "workspace_x_max": self.workspace_x_max,
            "workspace_y_abs": self.workspace_y_abs,
            "workspace_z_max": self.workspace_z_max,
            "min_inter_arm_dist": self.min_inter_arm_dist,
            "max_tcp_step_m": self.max_tcp_step_m,
            "max_joint_step_rad": self.max_joint_step_rad,
            "fault_trip_multiplier": self.fault_trip_multiplier,
            "heartbeat_timeout_s": self.heartbeat_timeout_s,
            "gripper_width_min_m": self.gripper_width_min_m,
            "gripper_width_max_m": self.gripper_width_max_m,
            "gripper_effort_max": self.gripper_effort_max,
            "wbc_leg_drift_rad": self.wbc_leg_drift_rad,
            "wbc_head_drift_rad": self.wbc_head_drift_rad,
            "ee_frames": list(self.ee_frames),
            "reference_frames": list(self.reference_frames),
            "mount_to_grasp_offset": list(self.mount_to_grasp_offset),
            "mount_workspace_x_slack_m": self.mount_workspace_x_slack_m,
        }

    @classmethod
    def from_json_file(cls, path: str) -> "BridgeSafetyConfig":
        """Load safety thresholds from ``g1_station.json`` using stdlib ``json`` only."""
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        cfg = cls()
        if isinstance(data.get("z_table_g1"), (int, float)):
            cfg.z_table_g1 = float(data["z_table_g1"])
        g = data.get("guardrails")
        if isinstance(g, dict):
            for key in (
                "z_margin",
                "torso_x_max",
                "torso_y_abs",
                "workspace_x_min",
                "workspace_x_max",
                "workspace_y_abs",
                "workspace_z_max",
                "min_inter_arm_dist",
                "max_tcp_step_m",
                "max_joint_step_rad",
                "fault_trip_multiplier",
                "heartbeat_timeout_s",
                "wbc_leg_drift_rad",
                "wbc_head_drift_rad",
            ):
                val = g.get(key)
                if isinstance(val, (int, float)):
                    setattr(cfg, key, float(val))
        t1 = data.get("track1_wbc")
        if isinstance(t1, dict):
            z_sdk = t1.get("z_table_sdk_m")
            if z_sdk is not None:
                if (
                    isinstance(z_sdk, bool)
                    or not isinstance(z_sdk, (int, float))
                    or not math.isfinite(float(z_sdk))
                ):
                    raise ValueError("track1_wbc.z_table_sdk_m must be a finite number")
                z_sdk_f = float(z_sdk)
                if not (0.1 < z_sdk_f < 1.5):
                    raise ValueError(
                        "track1_wbc.z_table_sdk_m must be in (0.1, 1.5), got %r" % (z_sdk_f,)
                    )
                cfg.z_table_sdk_m = z_sdk_f
            if isinstance(t1.get("leg_drift_fault_rad"), (int, float)):
                cfg.wbc_leg_drift_rad = float(t1["leg_drift_fault_rad"])
            if isinstance(t1.get("head_drift_fault_rad"), (int, float)):
                cfg.wbc_head_drift_rad = float(t1["head_drift_fault_rad"])
            ee = t1.get("ee_frames")
            if isinstance(ee, list) and len(ee) == 2:
                cfg.ee_frames = (str(ee[0]), str(ee[1]))
            ref = t1.get("reference_frames")
            if isinstance(ref, list) and len(ref) == 2:
                cfg.reference_frames = (str(ref[0]), str(ref[1]))
        t_grasp = data.get("t_tcp_to_grasp_offset")
        if isinstance(t_grasp, list) and len(t_grasp) == 3 and _is_finite_seq(t_grasp, 3):
            cfg.mount_to_grasp_offset = (
                MOUNT_TO_TCP_OFFSET_X + float(t_grasp[0]),
                float(t_grasp[1]),
                float(t_grasp[2]),
            )
        return cfg


def _is_finite_seq(seq: Sequence[Any], expected_len: int) -> bool:
    if len(seq) != expected_len:
        return False
    for x in seq:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return False
        if not math.isfinite(float(x)):
            return False
    return True


def _mount_pose_to_grasp_pos(pose_xyzw: Sequence[float], offset: Sequence[float]) -> np.ndarray:
    """Compute grasp-pad world position from normalized mount_link [x, y, z, qx, qy, qz, qw]."""
    x, y, z, w = float(pose_xyzw[3]), float(pose_xyzw[4]), float(pose_xyzw[5]), float(pose_xyzw[6])
    rot = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return np.asarray(pose_xyzw[:3], dtype=np.float64) + rot @ np.asarray(offset, dtype=np.float64)


def _encode_rgbd_response(side: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Encode RGB JPEG + zlib-compressed raw 16UC1 depth into JSON-safe RPC response.

    Stays compatible with ``HpuBridgeClient.request()`` without changing ``protocol.py``.
    """
    rgb_jpeg = bytes(payload["rgb_jpeg"])
    depth_bytes = bytes(payload["depth_bytes"])
    depth_zlib = zlib.compress(depth_bytes, level=1)
    return {
        "op": "capture_rgbd",
        "ok": True,
        "side": side,
        "width": int(payload["width"]),
        "height": int(payload["height"]),
        "format": str(payload.get("format", "16UC1")),
        "depth_scale": float(payload.get("depth_scale", 1000.0)),
        "depth_encoding": "zlib+base64",
        "rgb_jpeg_b64": base64.b64encode(rgb_jpeg).decode("ascii"),
        "depth_b64": base64.b64encode(depth_zlib).decode("ascii"),
        "timestamp_ns": payload.get("timestamp_ns"),
        "rgb_timestamp_ns": payload.get("rgb_timestamp_ns"),
        "depth_timestamp_ns": payload.get("depth_timestamp_ns"),
        "intrinsic": payload.get("intrinsic"),
        "extrinsic_base_link": payload.get("extrinsic_base_link"),
    }


def _extract_header_timestamp_ns(raw: Any) -> Optional[int]:
    if not isinstance(raw, dict):
        return None
    hdr = raw.get("header")
    if isinstance(hdr, dict):
        val = hdr.get("timestamp_ns")
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                return None
    return None


def _read_sdk_rgbd(robot: Any, sdk: Dict[str, Any], side: str) -> Dict[str, Any]:
    """Read paired RGB JPEG + raw 16UC1 depth from ``galbot_sdk`` (matches example4 schema)."""
    sensor_type = sdk["SensorType"]
    rgb_fmt = sdk["RgbOutputFormat"].JPEG
    if side == "left":
        rgb_sensor = sensor_type.LEFT_ARM_CAMERA
        depth_sensor = sensor_type.LEFT_ARM_DEPTH_CAMERA
    else:
        rgb_sensor = sensor_type.RIGHT_ARM_CAMERA
        depth_sensor = sensor_type.RIGHT_ARM_DEPTH_CAMERA

    rgb_raw = robot.get_rgb_data(rgb_sensor, rgb_fmt, once=False)
    rgb_jpeg = _extract_jpeg_bytes(rgb_raw)
    if not rgb_jpeg:
        raise RuntimeError("No RGB JPEG data returned for %s wrist camera" % (side,))

    depth_raw = robot.get_depth_data(depth_sensor)
    if not isinstance(depth_raw, dict) or "data" not in depth_raw:
        raise RuntimeError("Depth camera not ready for %s wrist camera" % (side,))
    width = int(depth_raw.get("width", 0))
    height = int(depth_raw.get("height", 0))
    if width <= 0 or height <= 0:
        raise RuntimeError("Invalid depth dimensions %dx%d for %s wrist camera" % (width, height, side))
    depth_bytes = bytes(depth_raw["data"])
    depth_scale = float(depth_raw.get("depth_scale", 1000.0))
    depth_fmt = str(depth_raw.get("format", "16UC1"))

    intrinsic = None
    try:
        intrinsic = _to_jsonable(robot.get_camera_intrinsic(depth_sensor))
    except Exception:
        intrinsic = None
    extrinsic = None
    try:
        extrinsic = _to_jsonable(robot.get_sensor_extrinsic(rgb_sensor, "base_link"))
    except Exception:
        extrinsic = None

    rgb_ts = _extract_header_timestamp_ns(rgb_raw)
    depth_ts = _extract_header_timestamp_ns(depth_raw)
    return {
        "rgb_jpeg": rgb_jpeg,
        "depth_bytes": depth_bytes,
        "width": width,
        "height": height,
        "format": depth_fmt,
        "depth_scale": depth_scale,
        "timestamp_ns": depth_ts if depth_ts is not None else rgb_ts,
        "rgb_timestamp_ns": rgb_ts,
        "depth_timestamp_ns": depth_ts,
        "intrinsic": intrinsic,
        "extrinsic_base_link": extrinsic,
    }


class _DepthEnabledGalbotSdkBackend(GalbotSdkBackend):
    """Opt-in GalbotSdkBackend subclass that also enables D405 wrist depth sensors."""

    def start(self) -> None:
        if self._started:
            return
        # Strict lazy import: keeps module importable on PCs without galbot_sdk.
        from galbot_sdk.g1 import (  # type: ignore[import-not-found]
            ControlStatus,
            G1JointGroup,
            GalbotRobot,
            JointCommand,
            RgbOutputFormat,
            SensorType,
            Trajectory,
            TrajectoryPoint,
        )

        self._sdk = {
            "ControlStatus": ControlStatus,
            "G1JointGroup": G1JointGroup,
            "GalbotRobot": GalbotRobot,
            "JointCommand": JointCommand,
            "RgbOutputFormat": RgbOutputFormat,
            "SensorType": SensorType,
            "Trajectory": Trajectory,
            "TrajectoryPoint": TrajectoryPoint,
        }
        self._cameras = {
            "top": SensorType.HEAD_LEFT_CAMERA,
            "left_wrist": SensorType.LEFT_ARM_CAMERA,
            "right_wrist": SensorType.RIGHT_ARM_CAMERA,
        }

        robot = GalbotRobot()
        sensors = {
            SensorType.HEAD_LEFT_CAMERA,
            SensorType.LEFT_ARM_CAMERA,
            SensorType.RIGHT_ARM_CAMERA,
            SensorType.LEFT_ARM_DEPTH_CAMERA,
            SensorType.RIGHT_ARM_DEPTH_CAMERA,
        }
        ok = robot.init(sensors)
        if ok is False:
            raise RuntimeError("GalbotRobot.init() returned False")
        self._robot = robot
        self._stop_event.clear()

        try:
            self._cached_device_info = _to_jsonable(robot.get_device_information())
            self._cached_device_error = None
        except Exception as exc:
            self._cached_device_info = None
            self._cached_device_error = str(exc)

        for idx, key in enumerate(CAMERA_KEYS):
            t = threading.Thread(
                target=self._camera_loop,
                args=(idx, key, self._cameras[key]),
                name="galbot-cam-%s" % (key,),
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        self._started = True

    def get_rgbd(self, side: str) -> Dict[str, Any]:
        robot = self._require_robot()
        return _read_sdk_rgbd(robot, self._sdk, side)


class _ClientConn:
    def __init__(self, writer: asyncio.StreamWriter, peer: str) -> None:
        self.writer = writer
        self.peer = peer
        self.write_lock = asyncio.Lock()

    async def send(self, header: Dict[str, Any], blobs: Sequence[bytes] = ()) -> None:
        async with self.write_lock:
            await write_frame(self.writer, header, blobs)


class HpuBridgeServer:
    """Asyncio framed-TCP server exposing Galbot G1 telemetry and guarded dual-track control."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        backend: Optional[RobotHardwareBackend] = None,
        readonly: bool = True,
        track: str = "track2",
        safety: Optional[BridgeSafetyConfig] = None,
        stream_hz: float = 30.0,
        state_hz: float = 60.0,
        enable_wrist_depth: bool = False,
    ) -> None:
        if track not in VALID_TRACKS:
            raise ValueError("Invalid track %r (expected 'track1' or 'track2')" % (track,))
        self._host = str(host)
        self._requested_port = int(port)
        self._bound_port = int(port)
        self.backend: RobotHardwareBackend = MockG1Backend() if backend is None else backend
        self.readonly = bool(readonly)
        self.track = str(track)
        self.safety = BridgeSafetyConfig() if safety is None else safety
        self.stream_hz = max(1.0, float(stream_hz))
        self.state_hz = max(self.stream_hz, float(state_hz))
        self.enable_wrist_depth = bool(enable_wrist_depth)

        self._held = False
        self._homing = False
        self._control_active = False
        self._faults: Dict[str, str] = {}
        self._last_client_traffic_ts = time.monotonic()
        self._active_client: Optional[_ClientConn] = None

        self._leg_ref: Optional[List[float]] = None
        self._head_ref: Optional[List[float]] = None
        self._last_ee_pos: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._seq = 0
        self._state_seq = 0

        self._clients: List[_ClientConn] = []
        self._server: Optional[asyncio.AbstractServer] = None
        self._broadcast_task: Optional[asyncio.Task] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._stopping = False

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def url(self) -> str:
        return "tcp://%s:%d" % (self._host, self._bound_port)

    @property
    def held(self) -> bool:
        return self._held

    @property
    def faults(self) -> Dict[str, str]:
        return dict(self._faults)

    def _latch_torso_head_ref(self, state: Dict[str, Any]) -> None:
        leg_q = state.get("leg_q")
        head_q = state.get("head_q")
        if isinstance(leg_q, list) and len(leg_q) == 5:
            self._leg_ref = [float(x) for x in leg_q]
        if isinstance(head_q, list) and len(head_q) == 2:
            self._head_ref = [float(x) for x in head_q]

    def _trigger_hold(self, reason: str, latch_fault: bool = False, fault_key: Optional[str] = None) -> None:
        """Hold robot in place safely (Track 1: clear EE cmd with hold=True; Track 2: hold q_meas)."""
        already_held = self._held
        self._held = True
        self._control_active = False
        if latch_fault:
            key = fault_key if fault_key is not None else reason
            self._faults[key] = reason
        if self.readonly or already_held:
            return
        try:
            if self.track == "track1":
                res = self.backend.clear_end_effector_command(hold=True)
            else:
                st = self.backend.get_state()
                q14 = list(st["left_arm"]) + list(st["right_arm"])
                if not st.get("feedback_valid", True) or not _is_finite_seq(q14, 14):
                    raise RuntimeError("hold has no valid measured joints")
                res = self.backend.set_joint_commands(q14, time_from_start_s=0.0)
            if str(res.get("status", "")).upper() != "SUCCESS":
                raise RuntimeError("hold SDK result: %s" % (res,))
        except Exception as exc:
            self._faults["hold_error"] = "%s: %s" % (type(exc).__name__, exc)

    def _check_wbc_drift(self, state: Dict[str, Any]) -> Optional[str]:
        if self.readonly or self.track != "track1" or self._held or self._homing:
            return None
        if self._leg_ref is None or self._head_ref is None:
            self._latch_torso_head_ref(state)
            return None
        leg_q = state.get("leg_q", [])
        head_q = state.get("head_q", [])
        if len(leg_q) == 5 and len(self._leg_ref) == 5:
            leg_diff = max(abs(float(leg_q[i]) - self._leg_ref[i]) for i in range(5))
            if leg_diff > self.safety.wbc_leg_drift_rad:
                detail = "leg drift %.4f rad exceeds limit %.4f rad" % (
                    leg_diff,
                    self.safety.wbc_leg_drift_rad,
                )
                self._trigger_hold(detail, latch_fault=True, fault_key="wbc_torso_head_drift")
                return detail
        if len(head_q) == 2 and len(self._head_ref) == 2:
            head_diff = max(abs(float(head_q[i]) - self._head_ref[i]) for i in range(2))
            if head_diff > self.safety.wbc_head_drift_rad:
                detail = "head drift %.4f rad exceeds limit %.4f rad" % (
                    head_diff,
                    self.safety.wbc_head_drift_rad,
                )
                self._trigger_hold(detail, latch_fault=True, fault_key="wbc_torso_head_drift")
                return detail
        return None

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        self._stopping = False
        self.backend.start()
        state = self.backend.get_state()
        if self.track == "track1":
            self._latch_torso_head_ref(state)

        self._server = await asyncio.start_server(
            self._handle_client,
            host=self._host,
            port=self._requested_port,
            limit=MAX_FRAME_BYTES,
        )
        sockets = self._server.sockets
        if sockets:
            addr = sockets[0].getsockname()
            self._bound_port = int(addr[1])
        self._last_client_traffic_ts = time.monotonic()
        self._broadcast_task = asyncio.ensure_future(self._broadcast_and_watchdog_loop())

    async def serve_forever(self) -> None:
        await self.start()
        assert self._stop_event is not None
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    async def stop(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        if self._stop_event is not None:
            self._stop_event.set()
        if self._broadcast_task is not None:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except (asyncio.CancelledError, Exception):
                pass
            self._broadcast_task = None
        if not self.readonly and self._control_active:
            self._trigger_hold("server_shutdown", latch_fault=False)
        for conn in list(self._clients):
            conn.writer.close()
        for conn in list(self._clients):
            try:
                await conn.writer.wait_closed()
            except Exception:
                pass
        self._clients.clear()
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None
        self.backend.close()

    async def _broadcast_and_watchdog_loop(self) -> None:
        assert self._stop_event is not None
        state_period = 1.0 / self.state_hz
        frame_period = 1.0 / self.stream_hz
        next_t = time.monotonic()
        next_frame_t = next_t
        while not self._stop_event.is_set():
            now = time.monotonic()
            # 1. Server-side heartbeat watchdog while control is active.
            if (
                not self.readonly
                and self._control_active
                and not self._held
                and not self._homing
                and (now - self._last_client_traffic_ts) > self.safety.heartbeat_timeout_s
            ):
                elapsed = now - self._last_client_traffic_ts
                self._trigger_hold(
                    "client heartbeat timeout (%.3fs > %.3fs)" % (elapsed, self.safety.heartbeat_timeout_s),
                    latch_fault=True,
                    fault_key="heartbeat_timeout",
                )

            # 2. Sample state + enforce Track 1 leg/head drift latch.
            state = self.backend.get_state()
            if not state.get("feedback_valid", True) and not self.readonly and not self._held:
                self._trigger_hold("invalid SDK feedback", latch_fault=True, fault_key="feedback")
            self._check_wbc_drift(state)

            # 3. Push lightweight 60 Hz JSON state packets + 30 Hz camera frame packets.
            if self._clients:
                send_frame = now >= next_frame_t - 1e-6
                if send_frame:
                    next_frame_t = max(next_frame_t + frame_period, now)
                    jpegs, frame_ts = self.backend.get_latest_cameras()
                    self._seq += 1
                    header: Dict[str, Any] = {
                        "op": "frame",
                        "seq": self._seq,
                        "left_arm": state["left_arm"],
                        "right_arm": state["right_arm"],
                        "leg_q": state["leg_q"],
                        "head_q": state["head_q"],
                        "gripper_widths_m": state["gripper_widths_m"],
                        "wbc_poses": state["wbc_poses"],
                        "frame_ts": frame_ts,
                        "feedback_ts": state["feedback_ts"],
                        "feedback_valid": state.get("feedback_valid", True),
                        "feedback_error": state.get("feedback_error"),
                        "held": self._held,
                        "faults": dict(self._faults),
                        "readonly": self.readonly,
                        "track": self.track,
                    }
                    blobs_to_send: Sequence[bytes] = jpegs
                else:
                    self._state_seq += 1
                    header = {
                        "op": "state",
                        "seq": self._state_seq,
                        "left_arm": state["left_arm"],
                        "right_arm": state["right_arm"],
                        "leg_q": state["leg_q"],
                        "head_q": state["head_q"],
                        "gripper_widths_m": state["gripper_widths_m"],
                        "wbc_poses": state["wbc_poses"],
                        "feedback_ts": state["feedback_ts"],
                        "feedback_valid": state.get("feedback_valid", True),
                        "feedback_error": state.get("feedback_error"),
                        "held": self._held,
                        "faults": dict(self._faults),
                        "readonly": self.readonly,
                        "track": self.track,
                    }
                    blobs_to_send = ()

                dead: List[_ClientConn] = []
                for conn in list(self._clients):
                    try:
                        await conn.send(header, blobs_to_send)
                    except Exception:
                        dead.append(conn)
                for conn in dead:
                    if conn in self._clients:
                        self._clients.remove(conn)

            next_t += state_period
            delay = next_t - time.monotonic()
            if delay > 0.0:
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass
            else:
                next_t = time.monotonic()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        set_tcp_nodelay(writer)
        peer_info = writer.get_extra_info("peername")
        conn = _ClientConn(writer, str(peer_info))
        self._clients.append(conn)
        self._last_client_traffic_ts = time.monotonic()
        try:
            while not self._stopping:
                header, _blobs = await read_frame(reader)
                self._last_client_traffic_ts = time.monotonic()
                op = str(header.get("op", ""))
                req_id = header.get("id")
                resp = await self._dispatch(op, header, conn)
                if req_id is not None:
                    resp["id"] = req_id
                    await conn.send(resp)
                elif op == "ping":
                    await conn.send(resp)
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        except ProtocolError as exc:
            try:
                await conn.send({"op": "error", "ok": False, "error": str(exc)})
            except Exception:
                pass
        finally:
            if conn in self._clients:
                self._clients.remove(conn)
            if self._active_client is conn:
                self._active_client = None
                if not self.readonly and self._control_active:
                    self._trigger_hold("active client disconnected", latch_fault=False)
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    def _validate_and_clamp_q14(
        self,
        raw_q14: Sequence[Any],
        q_ref: Sequence[float],
    ) -> Tuple[bool, List[float], List[str], Optional[str], bool]:
        if not _is_finite_seq(raw_q14, 14):
            return False, [], [], "q14 must be 14 finite floats", True
        if not _is_finite_seq(q_ref, 14):
            return False, [], [], "measured joint reference contains non-finite values", True
        max_step = self.safety.max_joint_step_rad
        fault_step = max_step * self.safety.fault_trip_multiplier
        out: List[float] = []
        warnings: List[str] = []
        for i in range(14):
            q = float(raw_q14[i])
            ref = float(q_ref[i])
            lo, hi = ARM14_BOUNDS[i]
            if q < lo:
                q = lo
                warnings.append("j%d:bound_clamp" % (i,))
            elif q > hi:
                q = hi
                warnings.append("j%d:bound_clamp" % (i,))
            delta = q - ref
            if abs(delta) > fault_step:
                return (
                    False,
                    [],
                    warnings,
                    "joint %d step %.4f rad exceeds fault limit %.4f rad" % (i, abs(delta), fault_step),
                    True,
                )
            if abs(delta) > max_step:
                q = ref + math.copysign(max_step, delta)
                warnings.append("j%d:step_clamp" % (i,))
            out.append(q)
        return True, out, warnings, None, False

    def _validate_and_clamp_ee_poses(
        self,
        poses_in: Sequence[Sequence[Any]],
        state: Dict[str, Any],
    ) -> Tuple[bool, List[List[float]], List[str], Optional[str], bool]:
        if len(poses_in) != 2:
            return False, [], [], "poses_xyzw must contain exactly 2 poses [left, right]", False
        cleaned: List[List[float]] = []
        for side, pose in zip(("left", "right"), poses_in):
            if not _is_finite_seq(pose, 7):
                return False, [], [], "%s pose must be 7 finite floats [x,y,z,qx,qy,qz,qw]" % (side,), True
            vals = [float(x) for x in pose]
            qx, qy, qz, qw = vals[3], vals[4], vals[5], vals[6]
            qnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            if qnorm < 1e-6:
                return False, [], [], "%s quaternion norm too small: %.3e" % (side, qnorm), True
            vals[3] = qx / qnorm
            vals[4] = qy / qnorm
            vals[5] = qz / qnorm
            vals[6] = qw / qnorm
            cleaned.append(vals)

        s = self.safety
        z_floor = s.z_floor_for_track("track1")
        warnings: List[str] = []
        p_m_l = np.asarray(cleaned[0][:3], dtype=np.float64)
        p_m_r = np.asarray(cleaned[1][:3], dtype=np.float64)
        p_g_l = _mount_pose_to_grasp_pos(cleaned[0], s.mount_to_grasp_offset)
        p_g_r = _mount_pose_to_grasp_pos(cleaned[1], s.mount_to_grasp_offset)

        # Z-floor (protects both fingertip grasp point and wrist mount_link).
        for side, p_m, p_g in (("left", p_m_l, p_g_l), ("right", p_m_r, p_g_r)):
            min_z = min(float(p_g[2]), float(p_m[2]))
            if min_z < z_floor:
                if s.strict_z_floor:
                    return (
                        False,
                        [],
                        warnings,
                        "%s z=%.4f (grasp=%.4f, mount=%.4f) below z_floor=%.4f"
                        % (side, min_z, p_g[2], p_m[2], z_floor),
                        False,
                    )
                dz = z_floor - min_z
                p_m[2] += dz
                p_g[2] += dz
                warnings.append("%s:z_floor_clamp" % (side,))

        # Torso BBox (blocks both fingertip grasp point and wrist mount_link chest intrusion).
        for side, p_m, p_g in (("left", p_m_l, p_g_l), ("right", p_m_r, p_g_r)):
            if (p_g[0] < s.torso_x_max and abs(p_g[1]) < s.torso_y_abs) or (
                p_m[0] < s.torso_x_max and abs(p_m[1]) < s.torso_y_abs
            ):
                return (
                    False,
                    [],
                    warnings,
                    "%s pose grasp=[%.3f, %.3f, %.3f] mount=[%.3f, %.3f, %.3f] violates torso BBox"
                    % (side, p_g[0], p_g[1], p_g[2], p_m[0], p_m[1], p_m[2]),
                    True,
                )

        # Workspace fence (strict on grasp fingertips, slackened on wrist mount_link).
        slack = float(s.mount_workspace_x_slack_m)
        for side, p_m, p_g in (("left", p_m_l, p_g_l), ("right", p_m_r, p_g_r)):
            grasp_out = (
                p_g[0] < s.workspace_x_min
                or p_g[0] > s.workspace_x_max
                or abs(p_g[1]) > s.workspace_y_abs
                or p_g[2] < z_floor - 1e-12
                or p_g[2] > s.workspace_z_max
            )
            mount_out = (
                p_m[0] < (s.workspace_x_min - slack)
                or p_m[0] > s.workspace_x_max
                or abs(p_m[1]) > (s.workspace_y_abs + slack)
                or p_m[2] < z_floor - 1e-12
                or p_m[2] > (s.workspace_z_max + 0.20)
            )
            if grasp_out or mount_out:
                return (
                    False,
                    [],
                    warnings,
                    "%s pose grasp=[%.3f, %.3f, %.3f] mount=[%.3f, %.3f, %.3f] outside workspace fence"
                    % (side, p_g[0], p_g[1], p_g[2], p_m[0], p_m[1], p_m[2]),
                    True,
                )

        # Inter-arm distance (protects both fingertips and wrists).
        inter_dist = min(float(np.linalg.norm(p_g_l - p_g_r)), float(np.linalg.norm(p_m_l - p_m_r)))
        if inter_dist < s.min_inter_arm_dist:
            return (
                False,
                [],
                warnings,
                "inter-arm distance %.4f m below min %.4f m" % (inter_dist, s.min_inter_arm_dist),
                True,
            )

        # Step clamp / overflow fault (mount frame) with Z-floor re-check after clamp.
        prev_l: Optional[np.ndarray] = None
        prev_r: Optional[np.ndarray] = None
        if self._last_ee_pos is not None:
            prev_l, prev_r = self._last_ee_pos
        else:
            wbc = state.get("wbc_poses") or {}
            lee = wbc.get("lee_pose") or []
            ree = wbc.get("ree_pose") or []
            if len(lee) >= 3 and len(ree) >= 3:
                prev_l = np.asarray(lee[:3], dtype=np.float64)
                prev_r = np.asarray(ree[:3], dtype=np.float64)

        if prev_l is not None and prev_r is not None:
            fault_step = s.max_tcp_step_m * s.fault_trip_multiplier
            for side, p_m, q_row, p_prev in (
                ("left", p_m_l, cleaned[0], prev_l),
                ("right", p_m_r, cleaned[1], prev_r),
            ):
                delta = p_m - p_prev
                dist = float(np.linalg.norm(delta))
                if dist > fault_step:
                    return (
                        False,
                        [],
                        warnings,
                        "%s EE step %.4f m exceeds fault limit %.4f m" % (side, dist, fault_step),
                        True,
                    )
                if dist > s.max_tcp_step_m:
                    p_m[:] = p_prev + delta * (s.max_tcp_step_m / dist)
                    warnings.append("%s:ee_step_clamp" % (side,))
                    if not s.strict_z_floor:
                        p_g_clamped = _mount_pose_to_grasp_pos(
                            [float(p_m[0]), float(p_m[1]), float(p_m[2])] + q_row[3:7],
                            s.mount_to_grasp_offset,
                        )
                        min_z_after = min(float(p_g_clamped[2]), float(p_m[2]))
                        if min_z_after < z_floor:
                            p_m[2] += z_floor - min_z_after

        out_l = [float(p_m_l[0]), float(p_m_l[1]), float(p_m_l[2])] + cleaned[0][3:7]
        out_r = [float(p_m_r[0]), float(p_m_r[1]), float(p_m_r[2])] + cleaned[1][3:7]
        return True, [out_l, out_r], warnings, None, False

    def _sdk_fault(self, op: str, result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if str(result.get("status", "")).upper() == "SUCCESS":
            return None
        detail = "%s SDK result: %s" % (op, result)
        print("[bridge] SDK_STATUS wall_s=%.6f monotonic_s=%.6f %s" % (time.time(), time.monotonic(), detail), flush=True)
        self._trigger_hold(detail, latch_fault=True, fault_key="sdk_" + op)
        return {"op": op, "ok": False, "error": detail, "held": True,
                "faults": dict(self._faults), "result": result}

    async def _dispatch(self, op: str, msg: Dict[str, Any], conn: _ClientConn) -> Dict[str, Any]:
        try:
            return await self._dispatch_command(op, msg, conn)
        except Exception as exc:
            if op not in WRITE_OPS:
                raise
            return self._sdk_fault(op, {"status": "EXCEPTION", "detail": str(exc)})

    async def _dispatch_command(self, op: str, msg: Dict[str, Any], conn: _ClientConn) -> Dict[str, Any]:
        # Hard physical --readonly lock: reject ALL write ops BEFORE touching backend.
        if op in WRITE_OPS and self.readonly:
            return {
                "op": op,
                "ok": False,
                "error": "HPU bridge is in --readonly mode; write op %r rejected" % (op,),
                "readonly": True,
            }

        if op == "ping":
            return {
                "op": "ping",
                "ok": True,
                "t": msg.get("t"),
                "server_ts": time.monotonic(),
                "held": self._held,
                "faults": dict(self._faults),
                "readonly": self.readonly,
                "track": self.track,
            }

        if op == "get_info":
            st = self.backend.get_state()
            return {
                "op": "get_info",
                "ok": True,
                "readonly": self.readonly,
                "track": self.track,
                "held": self._held,
                "faults": dict(self._faults),
                "wbc_ready": bool(st.get("wbc_ready", False)),
                "safety": self.safety.to_dict(self.track),
                "enable_wrist_depth": self.enable_wrist_depth,
                "info": self.backend.get_info(),
            }

        if op == "capture_rgbd":
            return self._handle_capture_rgbd(msg)

        if op == "get_calibration":
            return {
                "op": "get_calibration",
                "ok": True,
                "calibration": self.backend.get_calibration(),
            }

        if op == "get_state":
            st = self.backend.get_state()
            return {
                "op": "get_state",
                "ok": True,
                "left_arm": st["left_arm"],
                "right_arm": st["right_arm"],
                "leg_q": st["leg_q"],
                "head_q": st["head_q"],
                "gripper_widths_m": st["gripper_widths_m"],
                "wbc_poses": st["wbc_poses"],
                "feedback_ts": st["feedback_ts"],
                "feedback_valid": st.get("feedback_valid", True),
                "feedback_error": st.get("feedback_error"),
                "wbc_ready": bool(st.get("wbc_ready", False)),
                "held": self._held,
                "faults": dict(self._faults),
                "readonly": self.readonly,
                "track": self.track,
            }

        if op == "set_track":
            target = str(msg.get("track", "")).strip().lower()
            if target not in VALID_TRACKS:
                return {"op": "set_track", "ok": False, "error": "Invalid track %r" % (target,)}
            st = self.backend.get_state()
            wbc_ready = bool(st.get("wbc_ready", False))
            if target == "track1" and not wbc_ready:
                return {"op": "set_track", "ok": False, "error": _WBC_MISSING_MSG, "wbc_ready": False}
            self.track = target
            self._last_ee_pos = None
            if target == "track1":
                self._latch_torso_head_ref(st)
            return {
                "op": "set_track",
                "ok": True,
                "track": self.track,
                "wbc_ready": wbc_ready,
                "safety": self.safety.to_dict(self.track),
            }

        if op == "hold":
            self._trigger_hold("client_hold", latch_fault=False)
            return {
                "op": "hold",
                "ok": True,
                "held": self._held,
                "faults": dict(self._faults),
                "readonly": self.readonly,
            }

        if op == "resume":
            if any(k.startswith("sdk_") or k == "hold_error" for k in self._faults) and not msg.get("ack_sdk_fault"):
                return {"op": op, "ok": False, "held": True, "faults": dict(self._faults),
                        "error": "SDK fault requires explicit acknowledgement after controller recovery"}
            st = self.backend.get_state()
            if not st.get("feedback_valid", True):
                return {"op": op, "ok": False, "held": True, "faults": dict(self._faults),
                        "error": "invalid joint/gripper feedback"}
            self._faults.clear()
            self._held = False
            self._control_active = False
            self._last_client_traffic_ts = time.monotonic()
            self._last_ee_pos = None
            if self.track == "track1":
                self._latch_torso_head_ref(st)
            return {
                "op": "resume",
                "ok": True,
                "held": self._held,
                "faults": {},
                "readonly": self.readonly,
                "track": self.track,
            }

        if op in WRITE_OPS:
            if self._homing:
                return {
                    "op": op,
                    "ok": False,
                    "error": "move_home already in progress",
                    "held": self._held,
                    "faults": dict(self._faults),
                }
            if self._held or self._faults:
                allow_home_recovery = (
                    op == "move_home"
                    and bool(msg.get("allow_recovery", False))
                    and not any(k.startswith("sdk_") or k in ("hold_error", "feedback") for k in self._faults)
                    and all(k in RECOVERABLE_HOME_FAULTS for k in self._faults)
                )
                if not allow_home_recovery:
                    print(
                        "[bridge] REJECT op=%s held=%s faults=%s" % (op, self._held, dict(self._faults)),
                        flush=True,
                    )
                    return {
                        "op": op,
                        "ok": False,
                        "error": "bridge is held/faulted; call 'resume' before sending write commands",
                        "held": self._held,
                        "faults": dict(self._faults),
                    }

        write_state = self.backend.get_state() if op in WRITE_OPS else {}
        if op in WRITE_OPS and not write_state.get("feedback_valid", True):
            self._trigger_hold("invalid SDK feedback", latch_fault=True, fault_key="feedback")
            return {"op": op, "ok": False, "held": True, "faults": dict(self._faults),
                    "error": "invalid SDK feedback"}

        if op == "cmd_joints":
            if self.track != "track2":
                return {
                    "op": op,
                    "ok": False,
                    "error": "cmd_joints requires track='track2' (current=%r)" % (self.track,),
                }
            if "q14" in msg:
                raw_q14 = msg["q14"]
            elif "left_arm" in msg and "right_arm" in msg:
                raw_q14 = list(msg["left_arm"]) + list(msg["right_arm"])
            else:
                return {"op": op, "ok": False, "error": "missing 'q14' (or 'left_arm'+'right_arm')"}
            if not isinstance(raw_q14, (list, tuple)):
                return {"op": op, "ok": False, "error": "q14 must be a list of 14 floats"}
            st = write_state
            q_meas = list(st["left_arm"]) + list(st["right_arm"])
            ok, clamped, warnings, err, trip = self._validate_and_clamp_q14(raw_q14, q_meas)
            if ok and warnings and msg.get("strict"):
                ok, trip, err = False, True, "joint command would require HPU clamp"
            if not ok:
                print(
                    "[bridge] REJECT op=cmd_joints trip=%s err=%s warnings=%s" % (trip, err, warnings),
                    flush=True,
                )
                if trip:
                    self._trigger_hold(err or "joint_guard_fault", latch_fault=True, fault_key="joint_guard")
                return {
                    "op": op,
                    "ok": False,
                    "error": err,
                    "warnings": warnings,
                    "faults": dict(self._faults),
                    "held": self._held,
                }
            tfs = float(msg.get("time_from_start_s", 0.0))
            if not math.isfinite(tfs) or tfs < 0.0:
                tfs = 0.0
            self._active_client = conn
            self._control_active = True
            res = self.backend.set_joint_commands(clamped, time_from_start_s=tfs)
            failure = self._sdk_fault(op, res)
            if failure is not None:
                return failure
            return {"op": op, "ok": True, "q14": clamped, "warnings": warnings, "result": res}

        if op == "cmd_joints_batch":
            if self.track != "track2":
                return {
                    "op": op,
                    "ok": False,
                    "error": "cmd_joints_batch requires track='track2' (current=%r)" % (self.track,),
                }
            points = msg.get("points")
            if not isinstance(points, list) or not points:
                return {"op": op, "ok": False, "error": "points must be a non-empty list of 14-float rows"}
            raw_times = msg.get("times_from_start_s")
            if raw_times is None:
                times = [i / 30.0 for i in range(len(points))]
            elif not isinstance(raw_times, list) or len(raw_times) != len(points):
                return {
                    "op": op,
                    "ok": False,
                    "error": "times_from_start_s length must match points length",
                }
            else:
                if not _is_finite_seq(raw_times, len(points)):
                    return {"op": op, "ok": False, "error": "times_from_start_s must be finite floats"}
                times = [float(t) for t in raw_times]

            st = write_state
            q_ref = list(st["left_arm"]) + list(st["right_arm"])
            clamped_pts: List[List[float]] = []
            warnings_all: List[str] = []
            for idx, row in enumerate(points):
                if not isinstance(row, (list, tuple)):
                    return {"op": op, "ok": False, "error": "point %d must be a list of 14 floats" % (idx,)}
                ok, clamped, warns, err, trip = self._validate_and_clamp_q14(row, q_ref)
                warnings_all.extend(["p%d:%s" % (idx, w) for w in warns])
                if ok and warns and msg.get("strict"):
                    ok, trip, err = False, True, "joint batch would require HPU clamp"
                if not ok:
                    if trip:
                        self._trigger_hold(
                            err or "joint_batch_guard_fault",
                            latch_fault=True,
                            fault_key="joint_guard",
                        )
                    return {
                        "op": op,
                        "ok": False,
                        "error": err,
                        "warnings": warnings_all,
                        "faults": dict(self._faults),
                        "held": self._held,
                    }
                clamped_pts.append(clamped)
                q_ref = clamped
            self._active_client = conn
            self._control_active = True
            res = self.backend.set_joint_commands_batch(clamped_pts, times)
            failure = self._sdk_fault(op, res)
            if failure is not None:
                return failure
            return {
                "op": op,
                "ok": True,
                "points": clamped_pts,
                "times_from_start_s": times,
                "warnings": warnings_all,
                "result": res,
            }

        if op == "cmd_ee_wbc":
            if self.track != "track1":
                return {
                    "op": op,
                    "ok": False,
                    "error": "cmd_ee_wbc requires track='track1' (current=%r)" % (self.track,),
                }
            st = write_state
            if not bool(st.get("wbc_ready", False)):
                return {"op": op, "ok": False, "error": _WBC_MISSING_MSG, "wbc_ready": False}
            drift_err = self._check_wbc_drift(st)
            if drift_err is not None:
                return {
                    "op": op,
                    "ok": False,
                    "error": drift_err,
                    "faults": dict(self._faults),
                    "held": self._held,
                }
            if "poses_xyzw" in msg:
                poses_in = msg["poses_xyzw"]
            elif "left_pose_xyzw" in msg and "right_pose_xyzw" in msg:
                poses_in = [msg["left_pose_xyzw"], msg["right_pose_xyzw"]]
            else:
                return {
                    "op": op,
                    "ok": False,
                    "error": "missing 'poses_xyzw' (or 'left_pose_xyzw'+'right_pose_xyzw')",
                }
            if not isinstance(poses_in, list):
                return {"op": op, "ok": False, "error": "poses_xyzw must be a list of 2 7D poses"}
            ok, clamped_poses, warnings, err, trip = self._validate_and_clamp_ee_poses(poses_in, st)
            if not ok:
                if trip:
                    self._trigger_hold(err or "wbc_guard_fault", latch_fault=True, fault_key="wbc_guard")
                return {
                    "op": op,
                    "ok": False,
                    "error": err,
                    "warnings": warnings,
                    "faults": dict(self._faults),
                    "held": self._held,
                }
            ee_frames = msg.get("ee_frames") or list(self.safety.ee_frames)
            ref_frames = msg.get("reference_frames") or list(self.safety.reference_frames)
            self._active_client = conn
            self._control_active = True
            self._last_ee_pos = (
                np.asarray(clamped_poses[0][:3], dtype=np.float64),
                np.asarray(clamped_poses[1][:3], dtype=np.float64),
            )
            res = self.backend.set_end_effector_command(clamped_poses, ee_frames, ref_frames)
            failure = self._sdk_fault(op, res)
            if failure is not None:
                return failure
            return {
                "op": op,
                "ok": True,
                "poses_xyzw": clamped_poses,
                "ee_frames": list(ee_frames),
                "reference_frames": list(ref_frames),
                "warnings": warnings,
                "result": res,
            }

        if op == "cmd_gripper":
            try:
                ee = _normalize_gripper_ee(msg.get("side", ""))
            except ValueError as exc:
                return {"op": op, "ok": False, "error": str(exc)}
            raw_w = msg.get("width_m")
            if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)) or not math.isfinite(float(raw_w)):
                return {"op": op, "ok": False, "error": "width_m must be a finite float"}
            raw_v = msg.get("velocity_mps", 0.1)
            raw_e = msg.get("effort", self.safety.gripper_effort_max)
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(float(raw_v)):
                return {"op": op, "ok": False, "error": "velocity_mps must be a finite float"}
            if isinstance(raw_e, bool) or not isinstance(raw_e, (int, float)) or not math.isfinite(float(raw_e)):
                return {"op": op, "ok": False, "error": "effort must be a finite float"}

            warnings: List[str] = []
            w = float(raw_w)
            if w < self.safety.gripper_width_min_m:
                w = self.safety.gripper_width_min_m
                warnings.append("gripper_width_clamp_min")
            elif w > self.safety.gripper_width_max_m:
                w = self.safety.gripper_width_max_m
                warnings.append("gripper_width_clamp_max")

            v = float(raw_v)
            if v < self.safety.gripper_velocity_min_mps:
                v = self.safety.gripper_velocity_min_mps
                warnings.append("gripper_velocity_clamp_min")
            elif v > self.safety.gripper_velocity_max_mps:
                v = self.safety.gripper_velocity_max_mps
                warnings.append("gripper_velocity_clamp_max")

            e = float(raw_e)
            if e < 0.0:
                e = 0.0
                warnings.append("gripper_effort_clamp_min")
            elif e > self.safety.gripper_effort_max:
                e = self.safety.gripper_effort_max
                warnings.append("gripper_effort_clamp_max")

            is_blocking = bool(msg.get("is_blocking", False))
            res = self.backend.set_gripper_command(
                ee,
                w,
                velocity_mps=v,
                effort=e,
                is_blocking=is_blocking,
            )
            failure = self._sdk_fault(op, res)
            if failure is not None:
                return failure
            return {
                "op": op,
                "ok": True,
                "side": ee,
                "width_m": w,
                "velocity_mps": v,
                "effort": e,
                "warnings": warnings,
                "result": res,
            }

        if op == "move_home":
            raw_q14 = msg.get("q14")
            if raw_q14 is None:
                target_q14 = list(DEFAULT_LEFT_ARM_Q) + list(DEFAULT_RIGHT_ARM_Q)
            elif not isinstance(raw_q14, (list, tuple)) or not _is_finite_seq(raw_q14, 14):
                return {"op": op, "ok": False, "error": "q14 must be 14 finite floats"}
            else:
                target_q14 = [float(x) for x in raw_q14]
            warnings: List[str] = []
            for i in range(14):
                lo, hi = ARM14_BOUNDS[i]
                if target_q14[i] < lo:
                    target_q14[i] = lo
                    warnings.append("j%d:bound_clamp" % (i,))
                elif target_q14[i] > hi:
                    target_q14[i] = hi
                    warnings.append("j%d:bound_clamp" % (i,))

            raw_leg_q = msg.get("leg_q")
            target_leg: Optional[List[float]] = None
            if raw_leg_q is not None:
                if not isinstance(raw_leg_q, (list, tuple)) or not _is_finite_seq(raw_leg_q, 5):
                    return {"op": op, "ok": False, "error": "leg_q must be 5 finite floats"}
                target_leg = [float(x) for x in raw_leg_q]
                for i in range(5):
                    lo, hi = LEG_BOUNDS[i]
                    if target_leg[i] < lo:
                        target_leg[i] = lo
                        warnings.append("leg%d:bound_clamp" % (i,))
                    elif target_leg[i] > hi:
                        target_leg[i] = hi
                        warnings.append("leg%d:bound_clamp" % (i,))

            raw_head_q = msg.get("head_q")
            target_head: Optional[List[float]] = None
            if raw_head_q is not None:
                if not isinstance(raw_head_q, (list, tuple)) or not _is_finite_seq(raw_head_q, 2):
                    return {"op": op, "ok": False, "error": "head_q must be 2 finite floats"}
                target_head = [float(x) for x in raw_head_q]
                for i in range(2):
                    lo, hi = HEAD_BOUNDS[i]
                    if target_head[i] < lo:
                        target_head[i] = lo
                        warnings.append("head%d:bound_clamp" % (i,))
                    elif target_head[i] > hi:
                        target_head[i] = hi
                        warnings.append("head%d:bound_clamp" % (i,))

            arm_cap = min(self.safety.move_home_max_speed_rad_s, MOVE_HOME_ARM_SPEED_HARD_CAP)
            speed = float(msg.get("speed_rad_s", 0.12))
            if not math.isfinite(speed) or speed <= 0.0:
                speed = 0.12
            if speed > arm_cap:
                speed = arm_cap
                warnings.append("speed_clamp")

            leg_head_speed = float(msg.get("leg_head_speed_rad_s", 0.08))
            if not math.isfinite(leg_head_speed) or leg_head_speed <= 0.0:
                leg_head_speed = 0.08
            if leg_head_speed > MOVE_HOME_LEG_HEAD_SPEED_HARD_CAP:
                leg_head_speed = MOVE_HOME_LEG_HEAD_SPEED_HARD_CAP
                warnings.append("leg_head_speed_clamp")

            open_grippers = bool(msg.get("open_grippers", False))
            g_vel = float(msg.get("gripper_velocity_mps", 0.1))
            if not math.isfinite(g_vel) or g_vel <= 0.0:
                g_vel = 0.1
            g_vel = max(self.safety.gripper_velocity_min_mps, min(self.safety.gripper_velocity_max_mps, g_vel))
            g_eff = float(msg.get("gripper_effort", 10.0))
            if not math.isfinite(g_eff) or g_eff <= 0.0:
                g_eff = 10.0
            g_eff = min(self.safety.gripper_effort_max, g_eff)

            raw_arm_order = msg.get("arm_order")
            if raw_arm_order is not None:
                if not isinstance(raw_arm_order, (list, tuple)) or not raw_arm_order:
                    return {"op": op, "ok": False, "error": "arm_order must be a non-empty list"}
                arm_order: Tuple[str, ...] = tuple(str(x) for x in raw_arm_order)
                if arm_order not in VALID_MOVE_HOME_ARM_ORDERS:
                    return {"op": op, "ok": False, "error": "invalid arm_order: %r" % (raw_arm_order,)}
            else:
                arm_order = ("both",)

            use_staged = (
                (target_leg is not None)
                or (target_head is not None)
                or open_grippers
                or (raw_arm_order is not None)
            )
            if use_staged and raw_arm_order is None:
                arm_order = ("left_arm", "right_arm")

            timeout_s = max(0.5, float(msg.get("timeout_s", 15.0)))
            is_blocking = bool(msg.get("is_blocking", True))
            self._active_client = conn
            self._control_active = True
            self._homing = True
            steps_executed: List[Dict[str, Any]] = []
            assert self._loop is not None

            def _is_ok_res(step_res: Dict[str, Any]) -> bool:
                return str(step_res.get("status", "")).upper() in ("SUCCESS", "OK")

            def _execute_staged_home() -> Dict[str, Any]:
                if self.track == "track1":
                    clr = self.backend.clear_end_effector_command(hold=True)
                    steps_executed.append({"group": "clear_wbc", "skipped": False, "status": clr.get("status")})
                    if not _is_ok_res(clr):
                        return clr
                cur_st = self.backend.get_state()
                if open_grippers:
                    for side in ("left", "right"):
                        gres = self.backend.set_gripper_command(
                            side,
                            W_MAX_M,
                            velocity_mps=g_vel,
                            effort=g_eff,
                            is_blocking=False,
                        )
                        steps_executed.append(
                            {"group": "%s_gripper" % side, "skipped": False, "status": gres.get("status")}
                        )
                        if not _is_ok_res(gres):
                            return gres
                if target_leg is not None:
                    cur_leg = cur_st.get("leg_q", [])
                    leg_delta = (
                        max(abs(t - float(c)) for t, c in zip(target_leg, cur_leg))
                        if len(cur_leg) == 5
                        else 1.0
                    )
                    if leg_delta > MOVE_HOME_LEG_HEAD_SKIP_EPS_RAD:
                        step_timeout = max(15.0, min(60.0, (leg_delta / leg_head_speed) + 8.0))
                        lres = self.backend.set_group_positions(
                            "leg",
                            target_leg,
                            speed_rad_s=leg_head_speed,
                            timeout_s=step_timeout,
                            is_blocking=is_blocking,
                        )
                        steps_executed.append(
                            {
                                "group": "leg",
                                "skipped": False,
                                "max_delta_rad": round(leg_delta, 6),
                                "speed_rad_s": leg_head_speed,
                                "status": lres.get("status"),
                            }
                        )
                        if not _is_ok_res(lres):
                            return lres
                    else:
                        steps_executed.append(
                            {"group": "leg", "skipped": True, "max_delta_rad": round(leg_delta, 6)}
                        )
                if target_head is not None:
                    cur_head = cur_st.get("head_q", [])
                    head_delta = (
                        max(abs(t - float(c)) for t, c in zip(target_head, cur_head))
                        if len(cur_head) == 2
                        else 1.0
                    )
                    if head_delta > MOVE_HOME_LEG_HEAD_SKIP_EPS_RAD:
                        step_timeout = max(15.0, min(60.0, (head_delta / leg_head_speed) + 8.0))
                        hres = self.backend.set_group_positions(
                            "head",
                            target_head,
                            speed_rad_s=leg_head_speed,
                            timeout_s=step_timeout,
                            is_blocking=is_blocking,
                        )
                        steps_executed.append(
                            {
                                "group": "head",
                                "skipped": False,
                                "max_delta_rad": round(head_delta, 6),
                                "speed_rad_s": leg_head_speed,
                                "status": hres.get("status"),
                            }
                        )
                        if not _is_ok_res(hres):
                            return hres
                    else:
                        steps_executed.append(
                            {"group": "head", "skipped": True, "max_delta_rad": round(head_delta, 6)}
                        )
                last_res: Dict[str, Any] = {"status": "SUCCESS"}
                for grp in arm_order:
                    if grp == "both":
                        cur_arms = list(cur_st.get("left_arm", [])) + list(cur_st.get("right_arm", []))
                        arm_delta = (
                            max(abs(t - float(c)) for t, c in zip(target_q14, cur_arms))
                            if len(cur_arms) == 14
                            else 1.0
                        )
                        step_timeout = max(timeout_s, min(60.0, (arm_delta / speed) + 8.0))
                        ares = self.backend.set_joint_positions(
                            target_q14,
                            speed,
                            step_timeout,
                            is_blocking,
                        )
                    elif grp == "left_arm":
                        cur_arm = cur_st.get("left_arm", [])
                        arm_delta = (
                            max(abs(t - float(c)) for t, c in zip(target_q14[:7], cur_arm))
                            if len(cur_arm) == 7
                            else 1.0
                        )
                        step_timeout = max(timeout_s, min(60.0, (arm_delta / speed) + 8.0))
                        ares = self.backend.set_group_positions(
                            "left_arm",
                            target_q14[:7],
                            speed_rad_s=speed,
                            timeout_s=step_timeout,
                            is_blocking=is_blocking,
                        )
                    else:
                        cur_arm = cur_st.get("right_arm", [])
                        arm_delta = (
                            max(abs(t - float(c)) for t, c in zip(target_q14[7:14], cur_arm))
                            if len(cur_arm) == 7
                            else 1.0
                        )
                        step_timeout = max(timeout_s, min(60.0, (arm_delta / speed) + 8.0))
                        ares = self.backend.set_group_positions(
                            "right_arm",
                            target_q14[7:14],
                            speed_rad_s=speed,
                            timeout_s=step_timeout,
                            is_blocking=is_blocking,
                        )
                    steps_executed.append(
                        {
                            "group": grp,
                            "skipped": False,
                            "max_delta_rad": round(arm_delta, 6),
                            "speed_rad_s": speed,
                            "status": ares.get("status"),
                        }
                    )
                    last_res = ares
                    if not _is_ok_res(ares):
                        return ares
                return last_res

            try:
                if not use_staged:
                    res = await self._loop.run_in_executor(
                        None,
                        self.backend.set_joint_positions,
                        target_q14,
                        speed,
                        timeout_s,
                        is_blocking,
                    )
                else:
                    res = await self._loop.run_in_executor(None, _execute_staged_home)
            finally:
                self._homing = False
            failure = self._sdk_fault(op, res)
            if failure is not None:
                return failure
            post_st = self.backend.get_state()
            self._faults.clear()
            self._held = False
            self._control_active = False
            self._last_client_traffic_ts = time.monotonic()
            self._last_ee_pos = None
            if self.track == "track1":
                self._latch_torso_head_ref(post_st)
            return {
                "op": op,
                "ok": True,
                "q14": target_q14,
                "leg_q": target_leg,
                "head_q": target_head,
                "speed_rad_s": speed,
                "leg_head_speed_rad_s": leg_head_speed,
                "arm_order": list(arm_order),
                "steps": steps_executed,
                "warnings": warnings,
                "result": res,
            }

        return {"op": op, "ok": False, "error": "unknown op: %r" % (op,)}

    def _handle_capture_rgbd(self, msg: Dict[str, Any]) -> Dict[str, Any]:
        """Read-only RPC returning wrist RGB JPEG + raw 16UC1 depth bytes when opted in."""
        if not self.enable_wrist_depth:
            return {
                "op": "capture_rgbd",
                "ok": False,
                "error": "wrist depth disabled; restart bridge with --enable-wrist-depth",
            }
        raw_side = str(msg.get("side", "left")).strip().lower()
        if raw_side in ("left", "l", "left_wrist", "left_arm"):
            side = "left"
            cam_idx = 1
        elif raw_side in ("right", "r", "right_wrist", "right_arm"):
            side = "right"
            cam_idx = 2
        else:
            return {
                "op": "capture_rgbd",
                "ok": False,
                "error": "invalid side %r (expected 'left' or 'right')" % (raw_side,),
            }

        getter = getattr(self.backend, "get_rgbd", None)
        if callable(getter):
            try:
                payload = getter(side)
            except Exception as exc:
                return {"op": "capture_rgbd", "ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
            if not isinstance(payload, dict) or not payload.get("depth_bytes") or not payload.get("rgb_jpeg"):
                return {"op": "capture_rgbd", "ok": False, "error": "backend returned empty RGB-D payload"}
            return _encode_rgbd_response(side, payload)

        if isinstance(self.backend, MockG1Backend):
            jpegs, _ts = self.backend.get_latest_cameras()
            rgb_jpeg = bytes(jpegs[cam_idx])
            width, height = 640, 360
            # Synthetic D405 depth in millimeters (depth_scale=1000.0): tabletop slope + target object.
            ys = np.linspace(0.45, 0.25, height, dtype=np.float32)[:, None]
            depth_m = np.broadcast_to(ys, (height, width)).copy()
            # Foreground object centered near grasp region
            depth_m[150:250, 260:380] = 0.21 if side == "left" else 0.22
            depth_u16 = np.clip(np.rint(depth_m * 1000.0), 0.0, 65535.0).astype("<u2")
            cal = self.backend.get_calibration().get("%s_wrist" % (side,), {})
            now_ns = int(time.time() * 1e9)
            return _encode_rgbd_response(
                side,
                {
                    "rgb_jpeg": rgb_jpeg,
                    "depth_bytes": depth_u16.tobytes(),
                    "width": width,
                    "height": height,
                    "format": "16UC1",
                    "depth_scale": 1000.0,
                    "timestamp_ns": now_ns,
                    "rgb_timestamp_ns": now_ns,
                    "depth_timestamp_ns": now_ns,
                    "intrinsic": cal.get("intrinsic"),
                    "extrinsic_base_link": cal.get("extrinsic_base_link"),
                },
            )

        # Fallback for plain GalbotSdkBackend instance whose robot already exposes depth.
        robot = getattr(self.backend, "_robot", None)
        sdk = getattr(self.backend, "_sdk", None)
        if robot is None or not sdk:
            return {
                "op": "capture_rgbd",
                "ok": False,
                "error": "backend does not expose RGB-D capture (restart with --enable-wrist-depth)",
            }
        try:
            payload = _read_sdk_rgbd(robot, sdk, side)
        except Exception as exc:
            return {"op": "capture_rgbd", "ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        return _encode_rgbd_response(side, payload)


class RunningBridge:
    """Handle returned by :func:`start_bridge_in_thread`."""

    def __init__(
        self,
        server: HpuBridgeServer,
        loop: asyncio.AbstractEventLoop,
        thread: threading.Thread,
    ) -> None:
        self.server = server
        self.backend = server.backend
        self.host = server.host
        self.port = server.port
        self.url = server.url
        self._loop = loop
        self._thread = thread
        self._stopped = False

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        if not self._loop.is_closed():
            fut = asyncio.run_coroutine_threadsafe(self.server.stop(), self._loop)
            try:
                fut.result(timeout=3.0)
            except Exception:
                pass
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=3.0)

    def __enter__(self) -> "RunningBridge":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def start_bridge_in_thread(
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    backend: Optional[RobotHardwareBackend] = None,
    readonly: bool = True,
    track: str = "track2",
    mock: bool = True,
    wbc_ready: bool = True,
    safety: Optional[BridgeSafetyConfig] = None,
    config_path: Optional[str] = None,
    stream_hz: float = 30.0,
    state_hz: float = 60.0,
    enable_wrist_depth: bool = False,
) -> RunningBridge:
    """Start an ``HpuBridgeServer`` on a daemon background thread (great for tests/mocks)."""
    if safety is None and config_path:
        safety = BridgeSafetyConfig.from_json_file(config_path)
    if backend is None:
        if mock:
            backend = MockG1Backend(wbc_ready=wbc_ready, fps=stream_hz)
        else:
            backend = _DepthEnabledGalbotSdkBackend() if enable_wrist_depth else GalbotSdkBackend()
    server = HpuBridgeServer(
        host=host,
        port=port,
        backend=backend,
        readonly=readonly,
        track=track,
        safety=safety,
        stream_hz=stream_hz,
        state_hz=state_hz,
        enable_wrist_depth=enable_wrist_depth,
    )

    ready = threading.Event()
    errors: List[BaseException] = []
    loop_holder: List[asyncio.AbstractEventLoop] = []

    def _runner() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop_holder.append(loop)
        try:
            loop.run_until_complete(server.start())
            ready.set()
            assert server._stop_event is not None
            loop.run_until_complete(server._stop_event.wait())
        except BaseException as exc:
            errors.append(exc)
            ready.set()
        finally:
            try:
                loop.run_until_complete(server.stop())
            except Exception:
                pass
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    thread = threading.Thread(target=_runner, name="hpu-bridge-server", daemon=True)
    thread.start()
    ready.wait(timeout=5.0)
    if errors:
        raise errors[0]
    if not loop_holder:
        raise RuntimeError("Failed to start HpuBridgeServer event loop")
    return RunningBridge(server=server, loop=loop_holder[0], thread=thread)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Galbot G1 HPU Bridge Server (Python 3.8)")
    parser.add_argument("--host", default="192.168.1.88", help="Bind IP (default: 192.168.1.88)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind TCP port (default: 8780)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--readonly", dest="readonly", action="store_true", help="Read-only lock (default)")
    mode.add_argument("--enable-control", dest="readonly", action="store_false", help="Allow guarded writes")
    parser.set_defaults(readonly=True)
    parser.add_argument("--track", choices=("track2", "track1"), default="track2", help="Initial control track")
    parser.add_argument("--mock", action="store_true", help="Use offline MockG1Backend")
    wbc_grp = parser.add_mutually_exclusive_group()
    wbc_grp.add_argument("--wbc-ready", dest="wbc_ready", action="store_true", help="Mock wbc_ready=True (default)")
    wbc_grp.add_argument("--no-wbc-ready", dest="wbc_ready", action="store_false", help="Mock wbc_ready=False")
    parser.set_defaults(wbc_ready=True)
    parser.add_argument("--config", default=None, help="Optional path to g1_station.json")
    parser.add_argument("--stream-hz", type=float, default=30.0, help="Frame push frequency (default: 30 Hz)")
    parser.add_argument("--z-margin", type=float, default=None, help="Override Z-floor margin above z_table_g1 (m, >= 0.005)")
    parser.add_argument("--max-tcp-step-m", type=float, default=None, help="Override max Cartesian EE step per tick (m, > 0)")
    parser.add_argument("--max-joint-step-rad", type=float, default=None, help="Override max arm joint step per tick (rad, > 0)")
    parser.add_argument("--min-inter-arm-dist", type=float, default=None, help="Override min inter-arm distance (m, >= 0.03)")
    parser.add_argument(
        "--enable-wrist-depth",
        action="store_true",
        default=False,
        help="Opt-in: enable D405 wrist depth sensors and read-only capture_rgbd RPC (default: False)",
    )
    return parser


def _apply_safety_overrides(safety: BridgeSafetyConfig, args: argparse.Namespace) -> BridgeSafetyConfig:
    if args.z_margin is not None:
        val = float(args.z_margin)
        if not math.isfinite(val) or val < 0.005:
            raise ValueError("--z-margin must be finite and >= 0.005 m (got %r)" % (args.z_margin,))
        safety.z_margin = val
    if args.max_tcp_step_m is not None:
        val = float(args.max_tcp_step_m)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("--max-tcp-step-m must be finite and > 0 (got %r)" % (args.max_tcp_step_m,))
        safety.max_tcp_step_m = val
    if args.max_joint_step_rad is not None:
        val = float(args.max_joint_step_rad)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("--max-joint-step-rad must be finite and > 0 (got %r)" % (args.max_joint_step_rad,))
        safety.max_joint_step_rad = val
    if args.min_inter_arm_dist is not None:
        val = float(args.min_inter_arm_dist)
        if not math.isfinite(val) or val < 0.03:
            raise ValueError("--min-inter-arm-dist must be finite and >= 0.03 m (got %r)" % (args.min_inter_arm_dist,))
        safety.min_inter_arm_dist = val
    return safety


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    safety = BridgeSafetyConfig.from_json_file(args.config) if args.config else BridgeSafetyConfig()
    _apply_safety_overrides(safety, args)
    backend: RobotHardwareBackend
    if args.mock:
        backend = MockG1Backend(wbc_ready=args.wbc_ready, fps=args.stream_hz)
    elif args.enable_wrist_depth:
        backend = _DepthEnabledGalbotSdkBackend()
    else:
        backend = GalbotSdkBackend()
    server = HpuBridgeServer(
        host=args.host,
        port=args.port,
        backend=backend,
        readonly=args.readonly,
        track=args.track,
        safety=safety,
        stream_hz=args.stream_hz,
        enable_wrist_depth=args.enable_wrist_depth,
    )

    async def _run() -> None:
        await server.start()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, lambda: server._stop_event.set() if server._stop_event else None)
            except NotImplementedError:
                pass
        print(
            "HPU_BRIDGE_READY url=%s readonly=%s track=%s mock=%s"
            % (server.url, server.readonly, server.track, bool(args.mock)),
            flush=True,
        )
        print(
            "HPU_BRIDGE_SAFETY z_table=%.3f z_table_sdk=%s z_margin=%.3f z_floor=%.3f "
            "z_floor_t1=%.3f z_floor_t2=%.3f max_tcp_step_m=%.3f "
            "max_joint_step_rad=%.3f min_inter_arm_dist=%.3f"
            % (
                safety.z_table_g1,
                "None" if safety.z_table_sdk_m is None else ("%.4f" % safety.z_table_sdk_m),
                safety.z_margin,
                safety.z_floor_for_track(server.track),
                safety.z_floor_for_track("track1"),
                safety.z_floor_for_track("track2"),
                safety.max_tcp_step_m,
                safety.max_joint_step_rad,
                safety.min_inter_arm_dist,
            ),
            flush=True,
        )
        assert server._stop_event is not None
        try:
            await server._stop_event.wait()
        finally:
            await server.stop()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
