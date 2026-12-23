"""Hardware backend abstraction, lazy galbot_sdk 1.10.0 wrapper, and offline mock.

Strict Python 3.8.10 compatibility: uses only stdlib + numpy + lazy-imported
``galbot_sdk`` inside ``GalbotSdkBackend.start()``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
import struct
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LEFT_ARM_NAMES: Tuple[str, ...] = tuple("left_arm_joint%d" % i for i in range(1, 8))
RIGHT_ARM_NAMES: Tuple[str, ...] = tuple("right_arm_joint%d" % i for i in range(1, 8))
CAMERA_KEYS: Tuple[str, str, str] = ("top", "left_wrist", "right_wrist")
VALID_JOINT_GROUPS: Tuple[str, ...] = ("leg", "head", "left_arm", "right_arm")
GROUP_DOF: Dict[str, int] = {"leg": 5, "head": 2, "left_arm": 7, "right_arm": 7}

DEFAULT_LEG_Q: List[float] = [0.65, 1.60, 0.95, 0.0, 0.0]
DEFAULT_HEAD_Q: List[float] = [0.0, 0.45]
DEFAULT_LEFT_ARM_Q: List[float] = [-0.7685, 0.3282, 1.6733, -2.5082, -1.4358, 0.3064, -0.4721]
DEFAULT_RIGHT_ARM_Q: List[float] = [0.7685, -0.3282, -1.6733, 2.5082, 1.4358, -0.3064, 0.4721]

W_MAX_M: float = 0.085


def _norm_quat_xyzw(q: Sequence[float]) -> List[float]:
    arr = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [float(x / n) for x in arr]


def _normalize_gripper_ee(side: str) -> str:
    s = str(side).strip().lower()
    if s in ("left", "l", "left_gripper"):
        return "left_gripper"
    if s in ("right", "r", "right_gripper"):
        return "right_gripper"
    raise ValueError("Invalid gripper side %r (expected 'left' or 'right')" % (side,))


def _to_jsonable(obj: Any) -> Any:
    """Convert SDK return values (numpy arrays, nested objects) to JSON-safe Python types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return {str(k): _to_jsonable(v) for k, v in vars(obj).items() if not str(k).startswith("_")}
    return str(obj)


def _status_summary(status: Any) -> str:
    if status is None:
        return "ok"
    if hasattr(status, "name"):
        return str(status.name)
    return str(status)


def _extract_jpeg_bytes(raw: Any) -> Optional[bytes]:
    """Normalize ``galbot_sdk.get_rgb_data(..., RgbOutputFormat.JPEG, once=False)`` return."""
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray, memoryview)):
        b = bytes(raw)
        return b if b else None
    if isinstance(raw, np.ndarray):
        b = raw.tobytes()
        return b if b else None
    if isinstance(raw, dict):
        for key in ("data", "jpeg", "image", "rgb", "buffer"):
            val = raw.get(key)
            if val is not None:
                res = _extract_jpeg_bytes(val)
                if res is not None:
                    return res
        return None
    for attr in ("data", "image", "buffer"):
        if hasattr(raw, attr):
            res = _extract_jpeg_bytes(getattr(raw, attr))
            if res is not None:
                return res
    return None


# ---------------------------------------------------------------------------
# Pure-Python baseline 4:4:4 DC-block JPEG encoder (zero cv2/PIL dependency)
# ---------------------------------------------------------------------------

_STD_DC_LUM_BITS: Tuple[int, ...] = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
_STD_DC_LUM_VALS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
_STD_DC_CHR_BITS: Tuple[int, ...] = (0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0)
_STD_DC_CHR_VALS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
# Minimal spec-compliant AC table where symbol 0x00 (EOB) has code 0 (len 1).
_MIN_AC_BITS: Tuple[int, ...] = (1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
_MIN_AC_VALS: Tuple[int, ...] = (0x00, 0x01)


def _build_huff_table(bits: Sequence[int], vals: Sequence[int]) -> List[Tuple[int, int]]:
    table: List[Tuple[int, int]] = [(0, 0)] * 256
    code = 0
    idx = 0
    for bit_len in range(1, 17):
        count = bits[bit_len - 1]
        for _ in range(count):
            sym = vals[idx]
            table[sym] = (code, bit_len)
            code += 1
            idx += 1
        code <<= 1
    return table


_DC_LUM_TABLE = _build_huff_table(_STD_DC_LUM_BITS, _STD_DC_LUM_VALS)
_DC_CHR_TABLE = _build_huff_table(_STD_DC_CHR_BITS, _STD_DC_CHR_VALS)


def _jpeg_segment(marker: int, payload: bytes) -> bytes:
    return bytes((0xFF, marker)) + struct.pack(">H", len(payload) + 2) + payload


def _encode_block_rgb_jpeg(block_rgb: np.ndarray) -> bytes:
    """Encode an ``(H_blk, W_blk, 3)`` uint8 block grid into a valid baseline JPEG.

    Output pixel dimensions are ``(W_blk * 8, H_blk * 8)``. Uses Q[0] = 8 so the
    2D orthonormal DCT DC term ``8 * (level - 128)`` quantizes without drift.
    """
    arr = np.asarray(block_rgb, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("block_rgb must have shape (H_blk, W_blk, 3)")
    h_blk, w_blk, _ = arr.shape
    width = w_blk * 8
    height = h_blk * 8

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    y = np.rint(0.299 * r + 0.587 * g + 0.114 * b - 128.0).astype(np.int32)
    cb = np.rint(-0.168736 * r - 0.331264 * g + 0.5 * b).astype(np.int32)
    cr = np.rint(0.5 * r - 0.418688 * g - 0.081312 * b).astype(np.int32)
    y = np.clip(y, -128, 127).ravel().tolist()
    cb = np.clip(cb, -128, 127).ravel().tolist()
    cr = np.clip(cr, -128, 127).ravel().tolist()

    parts: List[bytes] = [b"\xFF\xD8"]  # SOI
    # APP0 JFIF
    parts.append(_jpeg_segment(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"))
    # DQT (table 0 = luminance, table 1 = chrominance); DC quant = 8, AC = 16
    q_table = bytes([8] + [16] * 63)
    parts.append(_jpeg_segment(0xDB, bytes([0x00]) + q_table))
    parts.append(_jpeg_segment(0xDB, bytes([0x01]) + q_table))
    # SOF0 (baseline DCT, 8-bit, 4:4:4 sampling)
    sof = struct.pack(">BHHB", 8, height, width, 3)
    sof += bytes((1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1))
    parts.append(_jpeg_segment(0xC0, sof))
    # DHT: DC lum (0x00), DC chr (0x01), AC lum (0x10), AC chr (0x11)
    parts.append(_jpeg_segment(0xC4, bytes([0x00]) + bytes(_STD_DC_LUM_BITS) + bytes(_STD_DC_LUM_VALS)))
    parts.append(_jpeg_segment(0xC4, bytes([0x01]) + bytes(_STD_DC_CHR_BITS) + bytes(_STD_DC_CHR_VALS)))
    parts.append(_jpeg_segment(0xC4, bytes([0x10]) + bytes(_MIN_AC_BITS) + bytes(_MIN_AC_VALS)))
    parts.append(_jpeg_segment(0xC4, bytes([0x11]) + bytes(_MIN_AC_BITS) + bytes(_MIN_AC_VALS)))
    # SOS header
    sos = bytes((3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0))
    parts.append(_jpeg_segment(0xDA, sos))

    # Entropy-coded scan data (DC differential + 1-bit AC EOB '0')
    out = bytearray()
    bit_buf = 0
    bit_count = 0
    prev_y = 0
    prev_cb = 0
    prev_cr = 0
    lum_tbl = _DC_LUM_TABLE
    chr_tbl = _DC_CHR_TABLE

    for i in range(len(y)):
        for val, prev_val, tbl in ((y[i], prev_y, lum_tbl), (cb[i], prev_cb, chr_tbl), (cr[i], prev_cr, chr_tbl)):
            diff = val - prev_val
            if diff == 0:
                code, length = tbl[0]
                bit_buf = (bit_buf << length) | code
                bit_count += length
            else:
                if diff > 0:
                    s = diff.bit_length()
                    amp = diff
                else:
                    s = (-diff).bit_length()
                    amp = diff + (1 << s) - 1
                code, length = tbl[s]
                bit_buf = (bit_buf << length) | code
                bit_count += length
                bit_buf = (bit_buf << s) | amp
                bit_count += s
            # AC EOB = symbol 0x00 -> code 0, length 1
            bit_buf <<= 1
            bit_count += 1
            while bit_count >= 8:
                bit_count -= 8
                byte_val = (bit_buf >> bit_count) & 0xFF
                out.append(byte_val)
                if byte_val == 0xFF:
                    out.append(0x00)
        prev_y = y[i]
        prev_cb = cb[i]
        prev_cr = cr[i]

    if bit_count > 0:
        pad = 8 - bit_count
        byte_val = ((bit_buf << pad) | ((1 << pad) - 1)) & 0xFF
        out.append(byte_val)
        if byte_val == 0xFF:
            out.append(0x00)

    parts.append(bytes(out))
    parts.append(b"\xFF\xD9")  # EOI
    return b"".join(parts)


_SYNTH_CACHE_LOCK = threading.Lock()
_SYNTH_CACHE: Optional[Tuple[bytes, bytes, bytes]] = None


def _make_mock_camera_jpegs() -> Tuple[bytes, bytes, bytes]:
    """Build and cache 3 valid synthetic JPEGs: (1280x992 top, 640x360 left, 640x360 right)."""
    global _SYNTH_CACHE
    with _SYNTH_CACHE_LOCK:
        if _SYNTH_CACHE is not None:
            return _SYNTH_CACHE

        # Top camera: 1280x992 -> 160x124 blocks
        top = np.full((124, 160, 3), (222, 224, 226), dtype=np.uint8)
        # Subtle grid lines for geometry/rectification visibility
        top[::12, :, :] = (190, 194, 198)
        top[:, ::12, :] = (190, 194, 198)
        # Warm tabletop surface in center/lower field
        top[42:118, 20:140, :] = (232, 224, 210)
        top[42:45, 20:140, :] = (120, 110, 96)
        top[115:118, 20:140, :] = (120, 110, 96)
        top[42:118, 20:23, :] = (120, 110, 96)
        top[42:118, 137:140, :] = (120, 110, 96)
        # Distinct tabletop colored blocks & target tray
        top[68:78, 52:62, :] = (220, 45, 45)    # red block
        top[76:86, 82:92, :] = (40, 170, 75)    # green block
        top[62:72, 108:118, :] = (45, 95, 220)  # blue block
        top[90:106, 98:124, :] = (175, 175, 182)  # tray outer
        top[92:104, 100:122, :] = (132, 134, 140)  # tray inner
        # Corner orientation markers
        top[2:8, 2:8, :] = (210, 70, 40)
        top[2:8, 152:158, :] = (40, 160, 80)
        top_jpeg = _encode_block_rgb_jpeg(top)

        # Left wrist camera: 640x360 -> 80x45 blocks
        lw = np.full((45, 80, 3), (205, 220, 238), dtype=np.uint8)
        lw[20:45, :, :] = (226, 218, 206)  # tabletop
        # Left & right gripper finger silhouettes
        lw[26:45, 8:18, :] = (55, 60, 68)
        lw[26:45, 62:72, :] = (55, 60, 68)
        # Red object in view
        lw[22:32, 34:46, :] = (220, 45, 45)
        lw_jpeg = _encode_block_rgb_jpeg(lw)

        # Right wrist camera: 640x360 -> 80x45 blocks
        rw = np.full((45, 80, 3), (206, 234, 216), dtype=np.uint8)
        rw[20:45, :, :] = (226, 218, 206)  # tabletop
        rw[26:45, 8:18, :] = (55, 60, 68)
        rw[26:45, 62:72, :] = (55, 60, 68)
        # Blue object in view
        rw[22:32, 34:46, :] = (45, 95, 220)
        rw_jpeg = _encode_block_rgb_jpeg(rw)

        _SYNTH_CACHE = (top_jpeg, lw_jpeg, rw_jpeg)
        return _SYNTH_CACHE


# ---------------------------------------------------------------------------
# Backend ABC + GalbotSdkBackend + MockG1Backend
# ---------------------------------------------------------------------------

class RobotHardwareBackend(ABC):
    """Abstract robot backend consumed by ``HpuBridgeServer``."""

    @abstractmethod
    def start(self) -> None:
        """Initialize hardware/sensors and start persistent camera streams."""

    @abstractmethod
    def close(self) -> None:
        """Stop camera streams and release resources."""

    @abstractmethod
    def get_latest_cameras(self) -> Tuple[List[bytes], List[float]]:
        """Return ``([top_jpeg, left_jpeg, right_jpeg], [t0, t1, t2])``."""

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """Return measured joints, grippers, WBC EE poses, feedback timestamp, and ``wbc_ready``."""

    @abstractmethod
    def get_calibration(self) -> Dict[str, Any]:
        """Return camera intrinsics and extrinsics relative to ``base_link``."""

    @abstractmethod
    def get_info(self) -> Dict[str, Any]:
        """Return device/firmware/BMS metadata and backend description."""

    @abstractmethod
    def set_joint_commands(self, q14: Sequence[float], time_from_start_s: float = 0.0) -> Dict[str, Any]:
        """Stream a 14-DoF dual-arm joint command."""

    @abstractmethod
    def set_joint_commands_batch(
        self,
        points: Sequence[Sequence[float]],
        times_from_start_s: Sequence[float],
    ) -> Dict[str, Any]:
        """Stream a batch trajectory of 14-DoF dual-arm joint points."""

    @abstractmethod
    def set_joint_positions(
        self,
        q14: Sequence[float],
        speed_rad_s: float = 0.12,
        timeout_s: float = 15.0,
        is_blocking: bool = True,
    ) -> Dict[str, Any]:
        """Move dual arms slowly to a target 14-DoF joint configuration."""

    @abstractmethod
    def set_group_positions(
        self,
        group: str,
        positions: Sequence[float],
        speed_rad_s: float = 0.08,
        timeout_s: float = 20.0,
        is_blocking: bool = True,
    ) -> Dict[str, Any]:
        """Move a single SDK joint group ('leg', 'head', 'left_arm', 'right_arm') slowly to target radians."""

    @abstractmethod
    def set_gripper_command(
        self,
        side: str,
        width_m: float,
        velocity_mps: float = 0.1,
        effort: float = 10.0,
        is_blocking: bool = False,
    ) -> Dict[str, Any]:
        """Command left or right gripper opening width in meters."""

    @abstractmethod
    def set_end_effector_command(
        self,
        poses_xyzw: Sequence[Sequence[float]],
        ee_frames: Sequence[str],
        reference_frames: Sequence[str],
    ) -> Dict[str, Any]:
        """Send Track 1 WBC end-effector poses ``[x, y, z, qx, qy, qz, qw]``."""

    @abstractmethod
    def clear_end_effector_command(self, hold: bool = True) -> Dict[str, Any]:
        """Stop/hold Track 1 WBC end-effector streaming."""


class GalbotSdkBackend(RobotHardwareBackend):
    """Real Galbot G1 backend wrapping ``galbot_sdk 1.10.0`` with lazy imports."""

    def __init__(self, camera_poll_sleep_s: float = 0.002) -> None:
        self._camera_poll_sleep_s = float(camera_poll_sleep_s)
        self._robot: Any = None
        self._sdk: Dict[str, Any] = {}
        self._cameras: Dict[str, Any] = {}
        self._cam_lock = threading.Lock()
        self._cam_jpegs: List[bytes] = [b"", b"", b""]
        self._cam_ts: List[float] = [0.0, 0.0, 0.0]
        self._stop_event = threading.Event()
        self._threads: List[threading.Thread] = []
        self._started = False
        self._cached_device_info: Optional[Any] = None
        self._cached_device_error: Optional[str] = None
        self._last_valid_state: Optional[Dict[str, Any]] = None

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
        }
        ok = robot.init(sensors)
        if ok is False:
            raise RuntimeError("GalbotRobot.init() returned False")
        self._robot = robot
        self._stop_event.clear()

        # Cache static device info once (blocks ~2.0 s inside galbot_sdk 1.10.0).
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

    @staticmethod
    def _extract_frame_marker(raw: Any) -> Any:
        if isinstance(raw, dict):
            hdr = raw.get("header")
            if isinstance(hdr, dict):
                stamp = hdr.get("timestamp_ns")
                if stamp is None:
                    stamp = hdr.get("stamp")
                if isinstance(stamp, dict):
                    return (stamp.get("sec"), stamp.get("nanosec"), hdr.get("seq"))
                if stamp is not None:
                    return (stamp, hdr.get("seq"))
                seq = hdr.get("seq")
                if seq is not None:
                    return ("seq", seq)
            elif hdr is not None:
                for attr in ("timestamp_ns", "stamp", "sec", "nanosec", "seq"):
                    if hasattr(hdr, attr):
                        val = getattr(hdr, attr)
                        if val is not None:
                            return (attr, str(val))
        return None

    def _camera_loop(self, idx: int, key: str, sensor: Any) -> None:
        rgb_fmt = self._sdk["RgbOutputFormat"].JPEG
        poll_sleep = max(self._camera_poll_sleep_s, 0.005)
        last_marker: Any = None
        last_jpeg: Optional[bytes] = None
        while not self._stop_event.is_set():
            try:
                # Persistent stream mode (once=False) avoids NvMMLite re-init bottleneck.
                raw = self._robot.get_rgb_data(sensor, rgb_fmt, once=False)
                jpeg = _extract_jpeg_bytes(raw)
                if jpeg:
                    marker = self._extract_frame_marker(raw)
                    is_new = (marker != last_marker) if marker is not None else (jpeg != last_jpeg)
                    if is_new or last_jpeg is None:
                        now = time.monotonic()
                        with self._cam_lock:
                            self._cam_jpegs[idx] = jpeg
                            self._cam_ts[idx] = now
                        last_marker = marker
                        last_jpeg = jpeg
            except Exception:
                pass
            time.sleep(poll_sleep)

    def close(self) -> None:
        self._stop_event.set()
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads.clear()
        robot = self._robot
        self._robot = None
        self._started = False
        if robot is not None:
            for meth in ("disconnect", "shutdown", "close"):
                fn = getattr(robot, meth, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
                    break

    def _require_robot(self) -> Any:
        if self._robot is None:
            raise RuntimeError("GalbotSdkBackend has not been started")
        return self._robot

    def get_latest_cameras(self) -> Tuple[List[bytes], List[float]]:
        with self._cam_lock:
            return list(self._cam_jpegs), list(self._cam_ts)

    def _read_group_positions(self, group_name: str, expected_len: int) -> List[float]:
        robot = self._require_robot()
        try:
            res = robot.get_joint_positions([group_name])
        except TypeError:
            res = robot.get_joint_positions(group_name)
        if isinstance(res, dict):
            vals = res.get(group_name, [])
        else:
            vals = list(res) if res is not None else []
        out = [float(x) for x in vals]
        if len(out) != expected_len or not all(math.isfinite(v) for v in out):
            raise ValueError("invalid %s joint feedback" % group_name)
        return out

    def get_state(self) -> Dict[str, Any]:
        try:
            state = self._sample_state()
            self._last_valid_state = state
            return state
        except Exception as exc:
            state = dict(self._last_valid_state or {
                "left_arm": [], "right_arm": [], "leg_q": [], "head_q": [],
                "gripper_widths_m": [], "wbc_poses": {}, "feedback_ts": None,
                "wbc_ready": False,
            })
            state.update(feedback_valid=False, feedback_error=str(exc))
            return state

    def _sample_state(self) -> Dict[str, Any]:
        robot = self._require_robot()
        left_arm = self._read_group_positions("left_arm", 7)
        right_arm = self._read_group_positions("right_arm", 7)
        leg_q = self._read_group_positions("leg", 5)
        head_q = self._read_group_positions("head", 2)

        widths: List[float] = []
        for ee in ("left_gripper", "right_gripper"):
            gs = robot.get_gripper_state(ee)
            w = gs.get("width") if isinstance(gs, dict) else getattr(gs, "width", None)
            if w is None or not math.isfinite(float(w)) or not 0.0 <= float(w) <= 0.12:
                raise ValueError("invalid %s width feedback" % ee)
            widths.append(float(w))

        wbc_raw: Dict[str, Any] = {}
        try:
            got = robot.get_wbc_end_effector_poses()
            if isinstance(got, dict):
                wbc_raw = got
        except Exception:
            wbc_raw = {}

        lee = [float(x) for x in (wbc_raw.get("lee_pose") or [])]
        ree = [float(x) for x in (wbc_raw.get("ree_pose") or [])]
        head_p = [float(x) for x in (wbc_raw.get("head_pose") or [])]
        wbc_ready = len(lee) >= 7 and len(ree) >= 7

        return {
            "left_arm": left_arm,
            "right_arm": right_arm,
            "leg_q": leg_q,
            "head_q": head_q,
            "gripper_widths_m": widths,
            "wbc_poses": {"lee_pose": lee, "ree_pose": ree, "head_pose": head_p},
            "feedback_ts": time.monotonic(),
            "feedback_valid": True,
            "wbc_ready": wbc_ready,
        }

    def get_calibration(self) -> Dict[str, Any]:
        robot = self._require_robot()
        calib: Dict[str, Any] = {}
        for key in CAMERA_KEYS:
            sensor = self._cameras[key]
            entry: Dict[str, Any] = {}
            try:
                entry["intrinsic"] = _to_jsonable(robot.get_camera_intrinsic(sensor))
            except Exception as exc:
                entry["intrinsic_error"] = str(exc)
            try:
                entry["extrinsic_base_link"] = _to_jsonable(robot.get_sensor_extrinsic(sensor, "base_link"))
            except Exception as exc:
                entry["extrinsic_error"] = str(exc)
            calib[key] = entry
        return calib

    def get_info(self) -> Dict[str, Any]:
        robot = self._require_robot()
        info: Dict[str, Any] = {"backend": "galbot_sdk"}
        if self._cached_device_info is not None:
            info["device"] = self._cached_device_info
        elif self._cached_device_error is not None:
            info["device_error"] = self._cached_device_error
        else:
            try:
                self._cached_device_info = _to_jsonable(robot.get_device_information())
                info["device"] = self._cached_device_info
            except Exception as exc:
                info["device_error"] = str(exc)
        try:
            info["bms"] = _to_jsonable(robot.get_bms_information())
        except Exception as exc:
            info["bms_error"] = str(exc)
        return info

    def set_joint_commands(self, q14: Sequence[float], time_from_start_s: float = 0.0) -> Dict[str, Any]:
        robot = self._require_robot()
        joint_cmd_cls = self._sdk["JointCommand"]
        cmds = []
        for q in q14:
            cmd = joint_cmd_cls()
            cmd.position = float(q)
            cmds.append(cmd)
        status = robot.set_joint_commands(
            cmds,
            joint_groups=["left_arm", "right_arm"],
            time_from_start_s=float(time_from_start_s),
        )
        return {"status": _status_summary(status)}

    def set_joint_commands_batch(
        self,
        points: Sequence[Sequence[float]],
        times_from_start_s: Sequence[float],
    ) -> Dict[str, Any]:
        robot = self._require_robot()
        traj_cls = self._sdk["Trajectory"]
        pt_cls = self._sdk["TrajectoryPoint"]
        joint_cmd_cls = self._sdk["JointCommand"]

        traj = traj_cls()
        traj.joint_groups = ["left_arm", "right_arm"]
        traj_points = []
        for q14, t_s in zip(points, times_from_start_s):
            pt = pt_cls()
            pt.time_from_start_second = float(t_s)
            cmds = []
            for q in q14:
                cmd = joint_cmd_cls()
                cmd.position = float(q)
                cmds.append(cmd)
            pt.joint_command_vec = cmds
            traj_points.append(pt)
        traj.points = traj_points
        status = robot.set_joint_commands_batch(traj)
        return {"status": _status_summary(status)}

    def set_joint_positions(
        self,
        q14: Sequence[float],
        speed_rad_s: float = 0.12,
        timeout_s: float = 15.0,
        is_blocking: bool = True,
    ) -> Dict[str, Any]:
        robot = self._require_robot()
        status = robot.set_joint_positions(
            [float(x) for x in q14],
            ["left_arm", "right_arm"],
            is_blocking=bool(is_blocking),
            speed_rad_s=float(speed_rad_s),
            timeout_s=float(timeout_s),
        )
        return {"status": _status_summary(status)}

    def set_group_positions(
        self,
        group: str,
        positions: Sequence[float],
        speed_rad_s: float = 0.08,
        timeout_s: float = 20.0,
        is_blocking: bool = True,
    ) -> Dict[str, Any]:
        if group not in GROUP_DOF:
            raise ValueError("Invalid joint group %r (expected one of %s)" % (group, VALID_JOINT_GROUPS))
        expected = GROUP_DOF[group]
        if len(positions) != expected:
            raise ValueError("Group %r expects %d joint values, got %d" % (group, expected, len(positions)))
        robot = self._require_robot()
        status = robot.set_joint_positions(
            [float(x) for x in positions],
            [group],
            is_blocking=bool(is_blocking),
            speed_rad_s=float(speed_rad_s),
            timeout_s=float(timeout_s),
        )
        return {"status": _status_summary(status), "group": group}

    def set_gripper_command(
        self,
        side: str,
        width_m: float,
        velocity_mps: float = 0.1,
        effort: float = 10.0,
        is_blocking: bool = False,
    ) -> Dict[str, Any]:
        robot = self._require_robot()
        ee = _normalize_gripper_ee(side)
        status = robot.set_gripper_command(
            ee,
            float(width_m),
            velocity_mps=float(velocity_mps),
            effort=float(effort),
            is_blocking=bool(is_blocking),
        )
        return {"status": _status_summary(status), "ee": ee}

    def set_end_effector_command(
        self,
        poses_xyzw: Sequence[Sequence[float]],
        ee_frames: Sequence[str],
        reference_frames: Sequence[str],
    ) -> Dict[str, Any]:
        robot = self._require_robot()
        status = robot.set_end_effector_command(
            [[float(x) for x in p] for p in poses_xyzw],
            list(ee_frames),
            list(reference_frames),
        )
        return {"status": _status_summary(status)}

    def clear_end_effector_command(self, hold: bool = True) -> Dict[str, Any]:
        robot = self._require_robot()
        status = robot.clear_end_effector_command(hold=bool(hold))
        return {"status": _status_summary(status), "hold": bool(hold)}


class MockG1Backend(RobotHardwareBackend):
    """Offline zero-hardware mock G1 backend producing valid synthetic JPEGs."""

    def __init__(self, wbc_ready: bool = True, fps: float = 30.0) -> None:
        self._lock = threading.Lock()
        self._wbc_ready = bool(wbc_ready)
        self._fps = max(1.0, float(fps))
        self._left_arm: List[float] = list(DEFAULT_LEFT_ARM_Q)
        self._right_arm: List[float] = list(DEFAULT_RIGHT_ARM_Q)
        self._leg_q: List[float] = list(DEFAULT_LEG_Q)
        self._head_q: List[float] = list(DEFAULT_HEAD_Q)
        self._gripper_widths_m: List[float] = [W_MAX_M, W_MAX_M]

        # Valid initial mount-frame EE poses well inside default dry-run workspace fence.
        q_init = _norm_quat_xyzw([0.0, 0.258819, -0.104528, 0.960230])
        q_init_r = _norm_quat_xyzw([0.0, 0.258819, 0.104528, 0.960230])
        self._lee_pose: List[float] = [0.42, 0.27, 1.08] + q_init
        self._ree_pose: List[float] = [0.42, -0.27, 1.08] + q_init_r
        self._head_pose: List[float] = [0.18, 0.0, 1.46, 0.0, 0.22, 0.0, 0.9755]

        self._jpegs: Tuple[bytes, bytes, bytes] = _make_mock_camera_jpegs()
        now = time.monotonic()
        self._cam_ts: List[float] = [now, now, now]
        self._command_log: List[Dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._cam_thread: Optional[threading.Thread] = None
        self._started = False

    @property
    def wbc_ready(self) -> bool:
        with self._lock:
            return self._wbc_ready

    @wbc_ready.setter
    def wbc_ready(self, value: bool) -> None:
        with self._lock:
            self._wbc_ready = bool(value)

    def set_wbc_ready(self, ready: bool) -> None:
        self.wbc_ready = ready

    @property
    def command_log(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._command_log)

    def clear_command_log(self) -> None:
        with self._lock:
            self._command_log.clear()

    def inject_leg_drift(self, delta: Any = 0.05, index: int = 0) -> None:
        """Inject drift on ``leg_q`` to exercise Track 1 torso/head drift latching."""
        with self._lock:
            if isinstance(delta, (list, tuple, np.ndarray)):
                vals = [float(x) for x in delta]
                if len(vals) != 5:
                    raise ValueError("leg drift vector must have length 5")
                self._leg_q = [self._leg_q[i] + vals[i] for i in range(5)]
            else:
                self._leg_q[int(index)] += float(delta)

    def inject_head_drift(self, delta: Any = 0.05, index: int = 1) -> None:
        """Inject drift on ``head_q`` to exercise Track 1 torso/head drift latching."""
        with self._lock:
            if isinstance(delta, (list, tuple, np.ndarray)):
                vals = [float(x) for x in delta]
                if len(vals) != 2:
                    raise ValueError("head drift vector must have length 2")
                self._head_q = [self._head_q[i] + vals[i] for i in range(2)]
            else:
                self._head_q[int(index)] += float(delta)

    def reset_torso_head(
        self,
        leg_q: Optional[Sequence[float]] = None,
        head_q: Optional[Sequence[float]] = None,
    ) -> None:
        with self._lock:
            self._leg_q = list(DEFAULT_LEG_Q if leg_q is None else [float(x) for x in leg_q])
            self._head_q = list(DEFAULT_HEAD_Q if head_q is None else [float(x) for x in head_q])

    def start(self) -> None:
        if self._started:
            return
        self._stop_event.clear()
        self._started = True
        self._cam_thread = threading.Thread(
            target=self._cam_loop,
            name="mock-g1-cams",
            daemon=True,
        )
        self._cam_thread.start()

    def _cam_loop(self) -> None:
        period = 1.0 / self._fps
        next_t = time.monotonic()
        while not self._stop_event.is_set():
            now = time.monotonic()
            with self._lock:
                self._cam_ts = [now, now, now]
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0.0:
                self._stop_event.wait(timeout=delay)
            else:
                next_t = time.monotonic()

    def close(self) -> None:
        self._stop_event.set()
        if self._cam_thread is not None:
            self._cam_thread.join(timeout=1.0)
            self._cam_thread = None
        self._started = False

    def get_latest_cameras(self) -> Tuple[List[bytes], List[float]]:
        with self._lock:
            return [self._jpegs[0], self._jpegs[1], self._jpegs[2]], list(self._cam_ts)

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            if self._wbc_ready:
                wbc_poses = {
                    "lee_pose": list(self._lee_pose),
                    "ree_pose": list(self._ree_pose),
                    "head_pose": list(self._head_pose),
                }
            else:
                wbc_poses = {"lee_pose": [], "ree_pose": [], "head_pose": []}
            return {
                "left_arm": list(self._left_arm),
                "right_arm": list(self._right_arm),
                "leg_q": list(self._leg_q),
                "head_q": list(self._head_q),
                "gripper_widths_m": list(self._gripper_widths_m),
                "wbc_poses": wbc_poses,
                "feedback_ts": time.monotonic(),
                "wbc_ready": self._wbc_ready,
            }

    def get_calibration(self) -> Dict[str, Any]:
        return {
            "top": {
                "model": "kannala_brandt",
                "width": 1280,
                "height": 992,
                "K": [[486.25, 0.0, 652.13], [0.0, 486.26, 480.43], [0.0, 0.0, 1.0]],
                "D": [0.2353, -0.0098, -0.1236, 0.0452],
                "extrinsic_base_link": [0.1794, 0.0276, 1.0658, 0.5126, -0.5124, 0.488, -0.4864],
            },
            "left_wrist": {"model": "inverse_brown_conrady", "width": 640, "height": 360},
            "right_wrist": {"model": "inverse_brown_conrady", "width": 640, "height": 360},
        }

    def get_info(self) -> Dict[str, Any]:
        return {
            "backend": "mock_g1",
            "device": {"model": "Galbot G1 (Mock)", "serial": "MOCK-G1-0001", "hardware_version": "2.2"},
            "bms": {"soc": 100.0, "voltage": 48.7, "temperature": 21.0},
            "wbc_ready": self.wbc_ready,
        }

    def set_joint_commands(self, q14: Sequence[float], time_from_start_s: float = 0.0) -> Dict[str, Any]:
        vals = [float(x) for x in q14]
        with self._lock:
            self._left_arm = vals[:7]
            self._right_arm = vals[7:14]
            self._command_log.append(
                {
                    "op": "set_joint_commands",
                    "ts": time.monotonic(),
                    "q14": vals,
                    "time_from_start_s": float(time_from_start_s),
                }
            )
        return {"status": "SUCCESS"}

    def set_joint_commands_batch(
        self,
        points: Sequence[Sequence[float]],
        times_from_start_s: Sequence[float],
    ) -> Dict[str, Any]:
        pts = [[float(x) for x in p] for p in points]
        ts = [float(t) for t in times_from_start_s]
        with self._lock:
            if pts:
                self._left_arm = pts[-1][:7]
                self._right_arm = pts[-1][7:14]
            self._command_log.append(
                {
                    "op": "set_joint_commands_batch",
                    "ts": time.monotonic(),
                    "points": pts,
                    "times_from_start_s": ts,
                }
            )
        return {"status": "SUCCESS", "count": len(pts)}

    def set_joint_positions(
        self,
        q14: Sequence[float],
        speed_rad_s: float = 0.12,
        timeout_s: float = 15.0,
        is_blocking: bool = True,
    ) -> Dict[str, Any]:
        vals = [float(x) for x in q14]
        with self._lock:
            self._left_arm = vals[:7]
            self._right_arm = vals[7:14]
            self._command_log.append(
                {
                    "op": "set_joint_positions",
                    "ts": time.monotonic(),
                    "q14": vals,
                    "speed_rad_s": float(speed_rad_s),
                    "timeout_s": float(timeout_s),
                    "is_blocking": bool(is_blocking),
                }
            )
        return {"status": "SUCCESS"}

    def set_group_positions(
        self,
        group: str,
        positions: Sequence[float],
        speed_rad_s: float = 0.08,
        timeout_s: float = 20.0,
        is_blocking: bool = True,
    ) -> Dict[str, Any]:
        if group not in GROUP_DOF:
            raise ValueError("Invalid joint group %r (expected one of %s)" % (group, VALID_JOINT_GROUPS))
        expected = GROUP_DOF[group]
        if len(positions) != expected:
            raise ValueError("Group %r expects %d joint values, got %d" % (group, expected, len(positions)))
        vals = [float(x) for x in positions]
        with self._lock:
            if group == "leg":
                self._leg_q = vals
            elif group == "head":
                self._head_q = vals
            elif group == "left_arm":
                self._left_arm = vals
            elif group == "right_arm":
                self._right_arm = vals
            self._command_log.append(
                {
                    "op": "set_group_positions",
                    "ts": time.monotonic(),
                    "group": group,
                    "positions": vals,
                    "speed_rad_s": float(speed_rad_s),
                    "timeout_s": float(timeout_s),
                    "is_blocking": bool(is_blocking),
                }
            )
        return {"status": "SUCCESS", "group": group}

    def set_gripper_command(
        self,
        side: str,
        width_m: float,
        velocity_mps: float = 0.1,
        effort: float = 10.0,
        is_blocking: bool = False,
    ) -> Dict[str, Any]:
        ee = _normalize_gripper_ee(side)
        idx = 0 if ee == "left_gripper" else 1
        with self._lock:
            self._gripper_widths_m[idx] = float(width_m)
            self._command_log.append(
                {
                    "op": "set_gripper_command",
                    "ts": time.monotonic(),
                    "ee": ee,
                    "width_m": float(width_m),
                    "velocity_mps": float(velocity_mps),
                    "effort": float(effort),
                    "is_blocking": bool(is_blocking),
                }
            )
        return {"status": "SUCCESS", "ee": ee}

    def set_end_effector_command(
        self,
        poses_xyzw: Sequence[Sequence[float]],
        ee_frames: Sequence[str],
        reference_frames: Sequence[str],
    ) -> Dict[str, Any]:
        poses = [[float(x) for x in p] for p in poses_xyzw]
        with self._lock:
            if not self._wbc_ready:
                return {"status": "UNAVAILABLE"}
            if len(poses) >= 2:
                self._lee_pose = list(poses[0])
                self._ree_pose = list(poses[1])
            self._command_log.append(
                {
                    "op": "set_end_effector_command",
                    "ts": time.monotonic(),
                    "poses_xyzw": poses,
                    "ee_frames": list(ee_frames),
                    "reference_frames": list(reference_frames),
                }
            )
        return {"status": "SUCCESS"}

    def clear_end_effector_command(self, hold: bool = True) -> Dict[str, Any]:
        with self._lock:
            self._command_log.append(
                {
                    "op": "clear_end_effector_command",
                    "ts": time.monotonic(),
                    "hold": bool(hold),
                }
            )
        return {"status": "SUCCESS", "hold": bool(hold)}
