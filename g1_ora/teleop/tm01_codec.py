"""Pure-Python protobuf wire decoders & official TM01 rule mapper (Py3.8+ stdlib only).

Decodes ``embosa_ws_bridge`` WebSocket JSON envelopes carrying:
  - ``galbot.sensor_proto.Joy`` (with fallback for ``singorix.proto.Joy``)
  - ``galbot.singorix_proto.SingoriXSensor`` (``joint_sensor_map``)

``Tm01Mapper`` mirrors the official TM01 button/joystick layout from
``/data/galbot/rc_record/config/scaled_device_params/scaled_device.yaml`` with
tabletop safety guards (hard speed cap <= 0.15 rad/s, smooth arm offset/ramp
on unlock, chassis disabled by default).
"""

from __future__ import annotations

import base64
import json
import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

MAX_SPEED_HARD_CAP: float = 0.15
GRIPPER_MIN_WIDTH_M: float = 0.0
GRIPPER_MAX_WIDTH_M: float = 0.085

# Upright leg curve: leg_joint1 + leg_joint3 == leg_joint2
LEG_PARKED_XYZ: Tuple[float, float, float] = (0.069, 0.233, 0.165)
LEG_RAISED_XYZ: Tuple[float, float, float] = (0.650, 1.600, 0.950)

DEFAULT_JOINT_LIMITS: Dict[str, Tuple[float, float]] = {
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

GROUP_JOINT_NAMES: Dict[str, Tuple[str, ...]] = {
    "leg": tuple("leg_joint%d" % i for i in range(1, 6)),
    "head": ("head_joint1", "head_joint2"),
    "left_arm": tuple("left_arm_joint%d" % i for i in range(1, 8)),
    "right_arm": tuple("right_arm_joint%d" % i for i in range(1, 8)),
}

# Official TM01 button names from scaled_device.yaml (18 buttons)
OFFICIAL_BUTTON_NAMES: Tuple[str, ...] = (
    "key1L", "key2L", "key3L", "key4L", "key5L", "key6L", "key7L", "key8L", "key9L",
    "key1R", "key2R", "key3R", "key4R", "key5R", "key6R", "key7R", "key8R", "key9R",
)

BUTTON_ALIAS_MAP: Dict[str, str] = {
    "key1L": "left_combo",
    "key2L": "left_record",
    "key3L": "left_takeover_switch",
    "key4L": "left_view_switch",
    "key5L": "left_arm_sync",
    "key6L": "left_gripper_active",
    "key7L": "left_stop",
    "key8L": "left_takeover",
    "key9L": "left_reversed",
    "key1R": "right_combo",
    "key2R": "right_record",
    "key3R": "right_takeover_switch",
    "key4R": "right_view_switch",
    "key5R": "right_arm_sync",
    "key6R": "right_gripper_active",
    "key7R": "right_stop",
    "key8R": "right_takeover",
    "key9R": "right_reversed",
}


# ---------------------------------------------------------------------------
# Pure-Python Protobuf 3 wire decoder
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int, end: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise ValueError("Varint too long")
    raise ValueError("Truncated varint")


def _to_int32(val: int) -> int:
    val &= 0xFFFFFFFF
    return val - 0x100000000 if val >= 0x80000000 else val


def _iter_fields(buf: bytes) -> List[Tuple[int, int, Any]]:
    """Yield (field_number, wire_type, raw_value) tuples from a proto3 buffer."""
    out: List[Tuple[int, int, Any]] = []
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if field_num == 0:
            raise ValueError("Invalid protobuf field number 0")
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos, end)
            out.append((field_num, wire_type, val))
        elif wire_type == 1:  # 64-bit
            if pos + 8 > end:
                raise ValueError("Truncated 64-bit field")
            out.append((field_num, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos, end)
            if pos + length > end:
                raise ValueError("Truncated length-delimited field")
            out.append((field_num, wire_type, buf[pos : pos + length]))
            pos += length
        elif wire_type == 5:  # 32-bit
            if pos + 4 > end:
                raise ValueError("Truncated 32-bit field")
            out.append((field_num, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ValueError("Unsupported protobuf wire type %d" % wire_type)
    return out


def _decode_header_frame_id(raw: bytes) -> str:
    for fnum, wtype, val in _iter_fields(raw):
        if fnum == 2 and wtype == 2:
            return val.decode("utf-8", errors="replace")
    return ""


def _decode_button(raw: bytes, idx: int, legacy: bool) -> Tuple[str, int]:
    name = ""
    status = 0
    for fnum, wtype, val in _iter_fields(raw):
        if legacy:
            if fnum == 3 and wtype == 2:
                name = val.decode("utf-8", errors="replace")
            elif fnum == 4 and wtype == 0:
                status = _to_int32(val)
        else:
            if fnum == 1 and wtype == 2:
                name = _decode_header_frame_id(val)
            elif fnum == 2 and wtype == 0:
                status = _to_int32(val)
    if not name:
        name = OFFICIAL_BUTTON_NAMES[idx] if idx < len(OFFICIAL_BUTTON_NAMES) else ("button_%d" % idx)
    return name, status


def _decode_axes(raw: bytes, idx: int, legacy: bool) -> Tuple[str, float]:
    name = ""
    value = 0.0
    for fnum, wtype, val in _iter_fields(raw):
        if legacy:
            if fnum == 3 and wtype == 2:
                name = val.decode("utf-8", errors="replace")
            elif fnum == 4 and wtype == 1:
                value = float(struct.unpack("<d", val)[0])
        else:
            if fnum == 1 and wtype == 2:
                name = _decode_header_frame_id(val)
            elif fnum == 2 and wtype == 1:
                value = float(struct.unpack("<d", val)[0])
    if not name:
        name = "axis_%d" % idx
    return name, value


def decode_joy_pb(raw: bytes, schema_hint: str = "") -> Dict[str, Any]:
    """Decode ``galbot.sensor_proto.Joy`` (or legacy ``singorix.proto.Joy``) bytes."""
    fields = _iter_fields(raw)
    hint = (schema_hint or "").lower()
    legacy = "singorix.proto.joy" in hint
    if not legacy and fields:
        # Auto-detect legacy singorix.proto.Joy if field 1 holds a Button with f3=string name.
        btn_fnum = 1 if any(f == 1 and w == 2 for f, w, _ in fields) and not any(f == 3 for f, _, _ in fields) else 2
        if btn_fnum == 1:
            sample = next(v for f, w, v in fields if f == 1 and w == 2)
            try:
                sub = _iter_fields(sample)
                if any(sf == 3 and sw == 2 for sf, sw, _ in sub):
                    legacy = True
            except Exception:
                pass

    buttons: Dict[str, int] = {}
    axes: Dict[str, float] = {}
    b_idx = 0
    a_idx = 0
    target_btn = 1 if legacy else 2
    target_axe = 2 if legacy else 3
    for fnum, wtype, val in fields:
        if fnum == target_btn and wtype == 2:
            bname, bval = _decode_button(val, b_idx, legacy)
            buttons[bname] = bval
            b_idx += 1
        elif fnum == target_axe and wtype == 2:
            aname, aval = _decode_axes(val, a_idx, legacy)
            axes[aname] = aval
            a_idx += 1
    return {"buttons": buttons, "axes": axes}


def _decode_joint_sensor(raw: bytes) -> Dict[str, Any]:
    names: List[str] = []
    positions: List[float] = []
    for fnum, wtype, val in _iter_fields(raw):
        if fnum == 2 and wtype == 2:
            names.append(val.decode("utf-8", errors="replace"))
        elif fnum == 3 and wtype == 1:
            positions.append(float(struct.unpack("<d", val)[0]))
        elif fnum == 3 and wtype == 2:
            # Proto3 packed repeated double
            if len(val) % 8 != 0:
                raise ValueError("Packed double field length %d not multiple of 8" % len(val))
            count = len(val) // 8
            if count > 0:
                positions.extend(float(x) for x in struct.unpack("<%dd" % count, val))
    return {"names": names, "positions": positions}


def decode_singorix_sensor_pb(raw: bytes) -> Dict[str, Dict[str, Any]]:
    """Decode ``galbot.singorix_proto.SingoriXSensor.joint_sensor_map`` (field 2)."""
    groups: Dict[str, Dict[str, Any]] = {}
    for fnum, wtype, val in _iter_fields(raw):
        if fnum == 2 and wtype == 2:
            key = ""
            sensor_raw = b""
            for ef, ew, ev in _iter_fields(val):
                if ef == 1 and ew == 2:
                    key = ev.decode("utf-8", errors="replace")
                elif ef == 2 and ew == 2:
                    sensor_raw = ev
            if key:
                groups[key] = _decode_joint_sensor(sensor_raw)
    return groups


def decode_ws_envelope(text: str) -> Optional[Dict[str, Any]]:
    """Parse an ``embosa_ws_bridge`` JSON text frame and decode its protobuf payload."""
    obj = json.loads(text)
    if not isinstance(obj, dict) or obj.get("op") != "message":
        return None
    topic = str(obj.get("topic", ""))
    msg_type = str(obj.get("type", ""))
    b64_data = obj.get("data")
    if not isinstance(b64_data, str) or not b64_data:
        return None
    raw = base64.b64decode(b64_data)
    if "Joy" in msg_type or topic.endswith("/joy") or topic.endswith("/states"):
        return {
            "topic": topic,
            "type": msg_type,
            "kind": "joy",
            "payload": decode_joy_pb(raw, schema_hint=msg_type),
        }
    if "SingoriXSensor" in msg_type or "scaled_device_robot_data" in topic:
        return {
            "topic": topic,
            "type": msg_type,
            "kind": "sensor",
            "payload": decode_singorix_sensor_pb(raw),
        }
    return {"topic": topic, "type": msg_type, "kind": "raw", "size": len(raw)}


# ---------------------------------------------------------------------------
# Official TM01 rule state machine with tabletop safety caps
# ---------------------------------------------------------------------------

def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _clamp_group(group: str, vals: Sequence[float]) -> List[float]:
    names = GROUP_JOINT_NAMES[group]
    return [_clamp(float(v), *DEFAULT_JOINT_LIMITS[n]) for n, v in zip(names, vals)]


def _apply_deadzone(val: float, deadzone: float) -> float:
    if not math.isfinite(val) or abs(val) <= deadzone:
        return 0.0
    sign = 1.0 if val > 0.0 else -1.0
    scaled = (abs(val) - deadzone) / max(1e-6, 1.0 - deadzone)
    return sign * _clamp(scaled, 0.0, 1.0)


# Real TM01 Joy button event codes (edge-encoded, omitted keys keep state)
KEY_RELEASED = 0
KEY_DOWN = 1
KEY_UP = 2
KEY_HOLD = 3


def _canonical_buttons(buttons: Dict[str, int]) -> Dict[str, int]:
    """Normalize both keyNL/keyNR and alias names into canonical alias keys."""
    out: Dict[str, int] = {}
    for k, v in buttons.items():
        iv = int(v)
        out[k] = iv
        alias = BUTTON_ALIAS_MAP.get(k)
        if alias:
            out[alias] = iv
    return out


class Tm01Mapper:
    """Maps official TM01 Joy + master arm joints to safe G1 joint/gripper targets.

    Official TM01 rules preserved 1:1 (verified against real TM01 capture):
      - Button messages are edge events (``1=DOWN``, ``3=HOLD``, ``2=UP``,
        empty ``{}`` keeps previous held state).
      - Stick axes: ``pole*_x`` = up/down (``100`` up, ``0`` down),
        ``pole*_y`` = left/right.
      - ``key7L`` / ``key7R`` (``left_stop`` / ``right_stop``): latch software E-stop
        on ``DOWN``/``HOLD`` (never on ``UP``).
      - ``key1L`` held + right stick: head yaw (``poleR_y`` -> ``head_joint1``)
        & pitch (``poleR_x`` -> ``head_joint2``).
      - ``key1R`` held + left stick: waist yaw (``poleL_y`` -> ``leg_joint4``)
        & lean (``poleL_x`` -> ``leg_joint5``).
      - Left stick (no combo, ``poleL_x``): torso lift along upright curve
        ``leg_joint1 + leg_joint3 == leg_joint2`` between parked & raised profiles.
      - ``key5L`` / ``key5R`` ``DOWN`` event: toggle left/right arm following with
        smooth offset capture on unlock so arms never jump.
      - ``triggerL_x`` / ``triggerR_x``: gripper width ``0.085 m`` (open) -> ``0.0 m`` (closed).
      - Chassis motion disabled by default (``enable_chassis=False``) near tabletop.
    """

    def __init__(
        self,
        *,
        initial_leg: Sequence[float] = (LEG_PARKED_XYZ[0], LEG_PARKED_XYZ[1], LEG_PARKED_XYZ[2], 0.0, 0.0),
        initial_head: Sequence[float] = (0.0, 0.45),
        initial_left_arm: Optional[Sequence[float]] = None,
        initial_right_arm: Optional[Sequence[float]] = None,
        max_speed_rad_s: float = 0.10,
        deadzone: float = 0.22,
        stick_center: float = 50.0,
        stick_half_range: float = 50.0,
        trigger_max: float = 100.0,
        trigger_deadzone: float = 0.12,
        enable_chassis: bool = False,
        max_chassis_linear_mps: float = 0.12,
        max_chassis_angular_rad_s: float = 0.20,
        leg_sign: float = 1.0,
        head_pitch_sign: float = 1.0,
        head_yaw_sign: float = 1.0,
        waist_yaw_sign: float = 1.0,
        waist_lean_sign: float = 1.0,
        left_arm_signs: Optional[Sequence[float]] = None,
        right_arm_signs: Optional[Sequence[float]] = None,
        lift_rate_per_s: float = 0.25,
    ) -> None:
        if not math.isfinite(max_speed_rad_s) or max_speed_rad_s <= 0.0 or max_speed_rad_s > MAX_SPEED_HARD_CAP + 1e-12:
            raise ValueError("max_speed_rad_s must be in (0, %.2f], got %s" % (MAX_SPEED_HARD_CAP, max_speed_rad_s))
        self.max_speed_rad_s = float(max_speed_rad_s)
        self.deadzone = float(max(0.0, min(0.5, deadzone)))
        self.stick_center = float(stick_center)
        self.stick_half_range = float(max(1e-6, stick_half_range))
        self.stick_centers: Dict[str, float] = {
            "poleL_x": self.stick_center,
            "poleL_y": self.stick_center,
            "poleR_x": self.stick_center,
            "poleR_y": self.stick_center,
        }
        self.trigger_max = float(max(1.0, trigger_max))
        self.trigger_deadzone = float(max(0.0, min(0.4, trigger_deadzone)))
        self.enable_chassis = bool(enable_chassis)
        self.max_chassis_linear_mps = _clamp(float(max_chassis_linear_mps), 0.0, 0.15)
        self.max_chassis_angular_rad_s = _clamp(float(max_chassis_angular_rad_s), 0.0, 0.30)
        self.lift_rate_per_s = float(max(0.01, lift_rate_per_s))

        self.leg_sign = float(leg_sign)
        self.head_pitch_sign = float(head_pitch_sign)
        self.head_yaw_sign = float(head_yaw_sign)
        self.waist_yaw_sign = float(waist_yaw_sign)
        self.waist_lean_sign = float(waist_lean_sign)
        self.left_arm_signs = [float(x) for x in (left_arm_signs if left_arm_signs is not None else [1.0] * 7)]
        self.right_arm_signs = [float(x) for x in (right_arm_signs if right_arm_signs is not None else [1.0] * 7)]

        self.leg_target: List[float] = _clamp_group("leg", initial_leg)
        self.head_target: List[float] = _clamp_group("head", initial_head)
        self.left_arm_target: Optional[List[float]] = (
            _clamp_group("left_arm", initial_left_arm) if initial_left_arm is not None else None
        )
        self.right_arm_target: Optional[List[float]] = (
            _clamp_group("right_arm", initial_right_arm) if initial_right_arm is not None else None
        )

        # Estimate initial lift parameter s in [0, 1] from leg_joint2.
        span2 = LEG_RAISED_XYZ[1] - LEG_PARKED_XYZ[1]
        self.lift_s: float = _clamp((self.leg_target[1] - LEG_PARKED_XYZ[1]) / max(1e-6, span2), 0.0, 1.0)

        self.estop_latched: bool = False
        self.left_arm_unlocked: bool = False
        self.right_arm_unlocked: bool = False
        self._left_arm_offset: Optional[List[float]] = None
        self._right_arm_offset: Optional[List[float]] = None
        self._btn_held: Dict[str, bool] = {}
        self.left_gripper_m: float = GRIPPER_MAX_WIDTH_M
        self.right_gripper_m: float = GRIPPER_MAX_WIDTH_M

    def _sync_lift_leg(self) -> None:
        s = _clamp(self.lift_s, 0.0, 1.0)
        self.lift_s = s
        j1 = LEG_PARKED_XYZ[0] + s * (LEG_RAISED_XYZ[0] - LEG_PARKED_XYZ[0])
        j3 = LEG_PARKED_XYZ[2] + s * (LEG_RAISED_XYZ[2] - LEG_PARKED_XYZ[2])
        # Enforce upright invariant j1 + j3 == j2 strictly.
        j2 = j1 + j3
        self.leg_target[0] = _clamp(j1, *DEFAULT_JOINT_LIMITS["leg_joint1"])
        self.leg_target[1] = _clamp(j2, *DEFAULT_JOINT_LIMITS["leg_joint2"])
        self.leg_target[2] = _clamp(j3, *DEFAULT_JOINT_LIMITS["leg_joint3"])

    def calibrate_stick_centers(self, joy: Dict[str, Any]) -> Dict[str, float]:
        """Record resting joystick readings as neutral zero (handles 45..53 rest offset)."""
        axes = joy.get("axes") or {}
        for k in ("poleL_x", "poleL_y", "poleR_x", "poleR_y"):
            if k in axes and math.isfinite(float(axes[k])):
                self.stick_centers[k] = float(axes[k])
        return dict(self.stick_centers)

    def _normalize_stick(self, axes: Dict[str, Any], name: str) -> float:
        if name not in axes:
            return 0.0
        raw = float(axes[name])
        if not math.isfinite(raw):
            return 0.0
        center = self.stick_centers.get(name, self.stick_center)
        norm = _clamp((raw - center) / self.stick_half_range, -1.0, 1.0)
        return _apply_deadzone(norm, self.deadzone)

    def clear_estop(self) -> None:
        """Explicit software reset of E-stop latch (never triggered automatically)."""
        self.estop_latched = False

    def lock_arms(self) -> None:
        """Immediately lock both arm followers and clear captured offsets."""
        self.left_arm_unlocked = False
        self.right_arm_unlocked = False
        self._left_arm_offset = None
        self._right_arm_offset = None

    def _process_button_events(self, raw_buttons: Dict[str, Any]) -> Dict[str, bool]:
        """Update held state from TM01 edge events (1=DOWN, 3=HOLD, 2/0=UP).

        Omitted keys (empty ``{}`` frames) keep their existing held state.
        Returns a mapping of canonical button aliases that fired KEY_DOWN.
        """
        pressed_down: Dict[str, bool] = {}
        for name, raw_status in raw_buttons.items():
            alias = BUTTON_ALIAS_MAP.get(name, name)
            status = int(raw_status)
            if status == KEY_DOWN:
                if not self._btn_held.get(alias, False):
                    pressed_down[alias] = True
                self._btn_held[alias] = True
            elif status == KEY_HOLD:
                self._btn_held[alias] = True
            elif status in (KEY_RELEASED, KEY_UP):
                self._btn_held[alias] = False
        return pressed_down

    def _map_trigger_width(self, raw_val: float) -> float:
        # Handle [0, trigger_max] range with resting deadzone to suppress 0..6 jitter.
        norm = _clamp(float(raw_val) / self.trigger_max, 0.0, 1.0)
        if norm <= self.trigger_deadzone:
            return GRIPPER_MAX_WIDTH_M
        frac = (norm - self.trigger_deadzone) / max(1e-6, 1.0 - self.trigger_deadzone)
        return GRIPPER_MAX_WIDTH_M * (1.0 - _clamp(frac, 0.0, 1.0))

    def _step_arm(
        self,
        group: str,
        current_target: Optional[List[float]],
        master_joints: Optional[Sequence[float]],
        offset: Optional[List[float]],
        signs: Sequence[float],
        max_step: float,
    ) -> Tuple[Optional[List[float]], bool]:
        if master_joints is None or len(master_joints) != 7 or offset is None:
            return current_target, False
        if current_target is None:
            current_target = _clamp_group(group, [master_joints[i] * signs[i] + offset[i] for i in range(7)])
        desired = _clamp_group(group, [master_joints[i] * signs[i] + offset[i] for i in range(7)])
        stepped: List[float] = []
        changed = False
        for i in range(7):
            delta = desired[i] - current_target[i]
            if abs(delta) > 1e-4:
                changed = True
            delta = _clamp(delta, -max_step, max_step)
            stepped.append(current_target[i] + delta)
        stepped = _clamp_group(group, stepped)
        return stepped, changed

    def update(
        self,
        joy: Dict[str, Any],
        dt_s: float,
        *,
        left_master: Optional[Sequence[float]] = None,
        right_master: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Advance state machine by ``dt_s`` and return safe command dict."""
        dt = _clamp(float(dt_s), 0.0, 0.2)
        max_step = self.max_speed_rad_s * max(dt, 0.02)
        pressed_down = self._process_button_events(joy.get("buttons") or {})
        axes = joy.get("axes") or {}

        # 1. Immediate E-stop check (key7L / key7R on DOWN or HOLD only, never UP)
        if (
            pressed_down.get("left_stop")
            or pressed_down.get("right_stop")
            or self._btn_held.get("left_stop")
            or self._btn_held.get("right_stop")
        ):
            self.estop_latched = True
            self.left_arm_unlocked = False
            self.right_arm_unlocked = False
            self._left_arm_offset = None
            self._right_arm_offset = None

        commands: Dict[str, Any] = {}
        if self.estop_latched:
            return {
                "estop": True,
                "left_arm_unlocked": False,
                "right_arm_unlocked": False,
                "commands": {},
                "chassis_vel": [0.0, 0.0, 0.0],
                "leg": list(self.leg_target),
                "head": list(self.head_target),
                "left_gripper_m": self.left_gripper_m,
                "right_gripper_m": self.right_gripper_m,
            }

        # 2. Arm follow toggle (KEY_DOWN of key5L / key5R) with smooth offset capture
        if pressed_down.get("left_arm_sync"):
            self.left_arm_unlocked = not self.left_arm_unlocked
            if self.left_arm_unlocked and left_master is not None and len(left_master) == 7:
                base_q = self.left_arm_target if self.left_arm_target is not None else [
                    left_master[i] * self.left_arm_signs[i] for i in range(7)
                ]
                self._left_arm_offset = [base_q[i] - left_master[i] * self.left_arm_signs[i] for i in range(7)]
            else:
                self._left_arm_offset = None

        if pressed_down.get("right_arm_sync"):
            self.right_arm_unlocked = not self.right_arm_unlocked
            if self.right_arm_unlocked and right_master is not None and len(right_master) == 7:
                base_q = self.right_arm_target if self.right_arm_target is not None else [
                    right_master[i] * self.right_arm_signs[i] for i in range(7)
                ]
                self._right_arm_offset = [base_q[i] - right_master[i] * self.right_arm_signs[i] for i in range(7)]
            else:
                self._right_arm_offset = None

        plx = self._normalize_stick(axes, "poleL_x")
        ply = self._normalize_stick(axes, "poleL_y")
        prx = self._normalize_stick(axes, "poleR_x")
        pry = self._normalize_stick(axes, "poleR_y")

        left_combo = bool(self._btn_held.get("left_combo", False))
        right_combo = bool(self._btn_held.get("right_combo", False))

        # 3. Combos and stick actions matching official TM01 rules
        #    Real TM01 axes: pole*_x = up/down (100 up, 0 down), pole*_y = left/right.
        leg_changed = False
        head_changed = False
        chassis_vel = [0.0, 0.0, 0.0]

        if left_combo:
            # Left stick button held + right stick -> head pitch (poleR_x) / yaw (poleR_y)
            if abs(prx) > 0.0 or abs(pry) > 0.0:
                dyaw = _clamp(self.head_yaw_sign * pry * self.max_speed_rad_s * dt, -max_step, max_step)
                dpitch = _clamp(self.head_pitch_sign * prx * self.max_speed_rad_s * dt, -max_step, max_step)
                self.head_target = _clamp_group("head", [self.head_target[0] + dyaw, self.head_target[1] + dpitch])
                head_changed = True
        elif right_combo:
            # Right stick button held + left stick -> waist lean (poleL_x) / yaw (poleL_y)
            if abs(plx) > 0.0 or abs(ply) > 0.0:
                dyaw = _clamp(self.waist_yaw_sign * ply * self.max_speed_rad_s * dt, -max_step, max_step)
                dlean = _clamp(self.waist_lean_sign * plx * self.max_speed_rad_s * dt, -max_step, max_step)
                self.leg_target[3] = _clamp(self.leg_target[3] + dyaw, *DEFAULT_JOINT_LIMITS["leg_joint4"])
                self.leg_target[4] = _clamp(self.leg_target[4] + dlean, *DEFAULT_JOINT_LIMITS["leg_joint5"])
                leg_changed = True
        else:
            # No combo: left stick up/down (poleL_x) -> torso vertical lift (upright curve)
            if abs(plx) > 0.0:
                prev_s = self.lift_s
                # Limit max joint velocity across j2 (largest span) to max_speed_rad_s.
                max_ds_speed = self.max_speed_rad_s / max(1e-6, LEG_RAISED_XYZ[1] - LEG_PARKED_XYZ[1])
                eff_rate = min(self.lift_rate_per_s, max_ds_speed)
                self.lift_s = _clamp(self.lift_s + self.leg_sign * plx * eff_rate * dt, 0.0, 1.0)
                if abs(self.lift_s - prev_s) > 1e-6:
                    self._sync_lift_leg()
                    leg_changed = True
            # Chassis velocity: right stick up/down=fwd/back, right stick L/R=strafe, left stick L/R=yaw.
            if self.enable_chassis and (abs(ply) > 0.0 or abs(prx) > 0.0 or abs(pry) > 0.0):
                chassis_vel = [
                    self.max_chassis_linear_mps * prx,
                    -self.max_chassis_linear_mps * pry,
                    -self.max_chassis_angular_rad_s * ply,
                ]

        if leg_changed:
            commands["leg"] = list(self.leg_target)
        if head_changed:
            commands["head"] = list(self.head_target)

        # 4. Arm following (only when explicitly unlocked via key5L/key5R)
        if self.left_arm_unlocked:
            new_l, changed_l = self._step_arm(
                "left_arm", self.left_arm_target, left_master, self._left_arm_offset, self.left_arm_signs, max_step
            )
            self.left_arm_target = new_l
            if changed_l and new_l is not None:
                commands["left_arm"] = list(new_l)
        if self.right_arm_unlocked:
            new_r, changed_r = self._step_arm(
                "right_arm", self.right_arm_target, right_master, self._right_arm_offset, self.right_arm_signs, max_step
            )
            self.right_arm_target = new_r
            if changed_r and new_r is not None:
                commands["right_arm"] = list(new_r)

        # 5. Gripper triggers
        if "triggerL_x" in axes:
            w_l = self._map_trigger_width(float(axes["triggerL_x"]))
            if abs(w_l - self.left_gripper_m) > 0.004:
                self.left_gripper_m = w_l
                commands["left_gripper_m"] = w_l
        if "triggerR_x" in axes:
            w_r = self._map_trigger_width(float(axes["triggerR_x"]))
            if abs(w_r - self.right_gripper_m) > 0.004:
                self.right_gripper_m = w_r
                commands["right_gripper_m"] = w_r

        return {
            "estop": False,
            "left_arm_unlocked": self.left_arm_unlocked,
            "right_arm_unlocked": self.right_arm_unlocked,
            "commands": commands,
            "chassis_vel": chassis_vel,
            "leg": list(self.leg_target),
            "head": list(self.head_target),
            "left_gripper_m": self.left_gripper_m,
            "right_gripper_m": self.right_gripper_m,
        }
