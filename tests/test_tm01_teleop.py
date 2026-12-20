"""Unit tests for Route 2 local TM01 codec, mapper, and readonly HPU teleop daemon."""

from __future__ import annotations

import ast
import base64
import json
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from g1_ora.teleop.tm01_codec import (  # noqa: E402
    GRIPPER_MAX_WIDTH_M,
    GRIPPER_MIN_WIDTH_M,
    Tm01Mapper,
    decode_joy_pb,
    decode_singorix_sensor_pb,
    decode_ws_envelope,
)
from scripts import hpu_teleop_daemon as daemon  # noqa: E402


# Minimal proto3 wire encoders for unit test fixtures
def _varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _ld(field_num: int, data: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(data)) + data


def _vi(field_num: int, val: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(val)


def _dbl(field_num: int, val: float) -> bytes:
    return _varint((field_num << 3) | 1) + struct.pack("<d", val)


def _encode_galbot_joy(buttons: Dict[str, int], axes: Dict[str, float]) -> bytes:
    out = bytearray()
    for name, status in buttons.items():
        hdr = _ld(2, name.encode("utf-8"))
        out += _ld(2, _ld(1, hdr) + _vi(2, status))
    for name, val in axes.items():
        hdr = _ld(2, name.encode("utf-8"))
        out += _ld(3, _ld(1, hdr) + _dbl(2, val))
    return bytes(out)


def _encode_singorix_sensor(groups: Dict[str, tuple[List[str], List[float]]], *, packed: bool = True) -> bytes:
    out = bytearray()
    for grp, (names, positions) in groups.items():
        js = bytearray()
        for n in names:
            js += _ld(2, n.encode("utf-8"))
        if packed:
            js += _ld(3, struct.pack("<%dd" % len(positions), *positions))
        else:
            for p in positions:
                js += _dbl(3, p)
        entry = _ld(1, grp.encode("utf-8")) + _ld(2, bytes(js))
        out += _ld(2, entry)
    return bytes(out)


def test_python38_ast_compatibility() -> None:
    for rel in ("g1_ora/teleop/tm01_codec.py", "scripts/hpu_teleop_daemon.py"):
        src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel, feature_version=(3, 8))


def test_decode_galbot_joy_and_ws_envelope() -> None:
    raw = _encode_galbot_joy(
        {"key1L": 1, "key5L": 0, "key7L": 0},
        {"poleL_y": 0.75, "poleR_x": -0.5, "triggerL_x": 60.0},
    )
    decoded = decode_joy_pb(raw, schema_hint="galbot.sensor_proto.Joy")
    assert decoded["buttons"] == {"key1L": 1, "key5L": 0, "key7L": 0}
    assert abs(decoded["axes"]["poleL_y"] - 0.75) < 1e-9
    assert abs(decoded["axes"]["poleR_x"] + 0.5) < 1e-9
    assert abs(decoded["axes"]["triggerL_x"] - 60.0) < 1e-9

    envelope = json.dumps(
        {
            "op": "message",
            "topic": "singorix_omnilink/joy",
            "type": "galbot.sensor_proto.Joy",
            "data": base64.b64encode(raw).decode("ascii"),
        }
    )
    env = decode_ws_envelope(envelope)
    assert env is not None and env["kind"] == "joy"
    assert env["payload"]["buttons"]["key1L"] == 1


@pytest.mark.parametrize("packed", [True, False])
def test_decode_singorix_sensor_packed_and_unpacked(packed: bool) -> None:
    names = [f"left_arm_joint{i}" for i in range(1, 8)]
    pos = [0.1, -0.2, 0.3, -0.4, 0.5, -0.1, 0.2]
    raw = _encode_singorix_sensor({"left_arm": (names, pos)}, packed=packed)
    decoded = decode_singorix_sensor_pb(raw)
    assert decoded["left_arm"]["names"] == names
    assert all(abs(a - b) < 1e-9 for a, b in zip(decoded["left_arm"]["positions"], pos))


def test_tm01_mapper_official_rules_and_safety() -> None:
    # Real hardware TM01 uses 0..100 sticks centered around ~50 with 45..53 rest jitter,
    # edge-encoded buttons (1=DOWN, 3=HOLD, 2=UP, {}=keep state), and pole*_x = up/down.
    hw_mapper = Tm01Mapper(
        initial_leg=(0.069, 0.233, 0.165, 0.0, 0.0),
        initial_head=(0.0, 0.45),
        max_speed_rad_s=0.10,
    )
    rest_joy = {
        "buttons": {},
        "axes": {"poleL_x": 46.0, "poleL_y": 53.0, "poleR_x": 50.0, "poleR_y": 45.0, "triggerL_x": 0.0, "triggerR_x": 0.0},
    }
    rest_out = hw_mapper.update(rest_joy, dt_s=0.1)
    assert rest_out["commands"] == {}

    # Full up push on real 0..100 stick (poleL_x=100) lifts torso keeping j1 + j3 == j2
    push_out = hw_mapper.update({"buttons": {}, "axes": {"poleL_x": 100.0}}, dt_s=0.1)
    assert "leg" in push_out["commands"]
    leg_hw = push_out["commands"]["leg"]
    assert leg_hw[1] > 0.233
    assert abs((leg_hw[0] + leg_hw[2]) - leg_hw[1]) < 1e-6

    mapper = Tm01Mapper(
        initial_leg=(0.069, 0.233, 0.165, 0.0, 0.0),
        initial_head=(0.0, 0.20),
        initial_left_arm=[0.0] * 7,
        max_speed_rad_s=0.10,
        stick_center=0.0,
        stick_half_range=1.0,
    )

    # 1. Torso lift uses poleL_x, keeps leg_joint1 + leg_joint3 == leg_joint2, chassis stays disabled
    out = mapper.update({"buttons": {}, "axes": {"poleL_x": 1.0, "poleR_y": 1.0, "poleR_x": 1.0}}, dt_s=0.1)
    assert out["chassis_vel"] == [0.0, 0.0, 0.0]
    assert "leg" in out["commands"]
    leg = out["commands"]["leg"]
    assert leg[1] > 0.233
    assert abs((leg[0] + leg[2]) - leg[1]) < 1e-6

    # 2. left_combo edge sequence: key1L: 1 -> {} -> key1L: 3 -> key1L: 2
    out = mapper.update({"buttons": {"key1L": 1}, "axes": {}}, dt_s=0.1)
    assert out["commands"] == {}
    # Empty {} frame while key1L is held keeps combo active -> steers head (poleR_x=pitch, poleR_y=yaw)
    out = mapper.update({"buttons": {}, "axes": {"poleR_x": 1.0, "poleR_y": 1.0}}, dt_s=0.1)
    assert "head" in out["commands"]
    assert out["commands"]["head"][0] > 0.0
    assert out["commands"]["head"][1] > 0.20
    # KEY_HOLD (3) keeps combo active
    out = mapper.update({"buttons": {"key1L": 3}, "axes": {"poleR_x": 1.0, "poleR_y": 0.0}}, dt_s=0.1)
    assert "head" in out["commands"]
    assert out["commands"]["head"][1] > 0.21
    # KEY_UP (2) releases combo cleanly so poleR_x no longer steers head
    out = mapper.update({"buttons": {"key1L": 2}, "axes": {"poleR_x": 1.0}}, dt_s=0.1)
    assert "head" not in out["commands"]

    # 3. right_combo held + left stick steers waist (poleL_x=lean, poleL_y=yaw)
    mapper.update({"buttons": {"key1R": 1}, "axes": {}}, dt_s=0.1)
    out = mapper.update({"buttons": {}, "axes": {"poleL_x": 1.0, "poleL_y": 1.0}}, dt_s=0.1)
    assert "leg" in out["commands"]
    assert out["commands"]["leg"][3] > 0.0
    assert out["commands"]["leg"][4] > 0.0
    mapper.update({"buttons": {"key1R": 2}, "axes": {}}, dt_s=0.1)

    # 4. Triggers suppress resting jitter (<= 12%) and map to gripper width [0.0, 0.085] m
    jitter_out = mapper.update({"buttons": {}, "axes": {"triggerL_x": 6.0, "triggerR_x": 0.0}}, dt_s=0.1)
    assert jitter_out["commands"] == {}
    assert abs(jitter_out["left_gripper_m"] - GRIPPER_MAX_WIDTH_M) < 1e-6

    out = mapper.update({"buttons": {}, "axes": {"triggerL_x": 100.0, "triggerR_x": 0.0}}, dt_s=0.1)
    assert abs(out["left_gripper_m"] - GRIPPER_MIN_WIDTH_M) < 1e-6
    assert abs(out["right_gripper_m"] - GRIPPER_MAX_WIDTH_M) < 1e-6

    # 5. left_arm_sync toggle: key5L: 1 -> {} -> key5L: 2 stays unlocked (no double toggle!)
    out = mapper.update({"buttons": {"key5L": 1}, "axes": {}}, dt_s=0.1, left_master=[0.5] * 7)
    assert out["left_arm_unlocked"] is True
    out = mapper.update({"buttons": {}, "axes": {}}, dt_s=0.1, left_master=[0.5] * 7)
    assert out["left_arm_unlocked"] is True
    out = mapper.update({"buttons": {"key5L": 2}, "axes": {}}, dt_s=0.1, left_master=[1.5] * 7)
    assert out["left_arm_unlocked"] is True
    assert "left_arm" in out["commands"]
    # Max step for 0.10 rad/s * 0.1 s = 0.01 rad
    assert all(abs(v) <= 0.0101 for v in out["commands"]["left_arm"])
    # Second key5L: 1 -> key5L: 2 locks it back
    out = mapper.update({"buttons": {"key5L": 1}, "axes": {}}, dt_s=0.1, left_master=[1.5] * 7)
    assert out["left_arm_unlocked"] is False
    out = mapper.update({"buttons": {"key5L": 2}, "axes": {}}, dt_s=0.1, left_master=[1.5] * 7)
    assert out["left_arm_unlocked"] is False

    # 6. left_stop: key7L: 1 latches E-stop; clear_estop() + key7L: 2 does NOT re-latch
    mapper.update({"buttons": {"key5L": 1}, "axes": {}}, dt_s=0.1, left_master=[1.5] * 7)
    out = mapper.update({"buttons": {"key7L": 1}, "axes": {"poleL_x": 1.0}}, dt_s=0.1, left_master=[2.0] * 7)
    assert out["estop"] is True
    assert out["left_arm_unlocked"] is False
    assert out["commands"] == {}
    mapper.clear_estop()
    out = mapper.update({"buttons": {"key7L": 2}, "axes": {}}, dt_s=0.1)
    assert out["estop"] is False


def test_tm01_mapper_lock_arms_clears_offsets() -> None:
    mapper = Tm01Mapper(
        initial_leg=(0.069, 0.233, 0.165, 0.0, 0.0),
        initial_head=(0.0, 0.45),
        initial_left_arm=[0.0] * 7,
        initial_right_arm=[0.0] * 7,
        max_speed_rad_s=0.10,
    )
    mapper.update({"buttons": {"key5L": 1, "key5R": 1}, "axes": {}}, dt_s=0.1, left_master=[0.2] * 7, right_master=[-0.2] * 7)
    assert mapper.left_arm_unlocked is True
    assert mapper.right_arm_unlocked is True
    assert mapper._left_arm_offset is not None
    assert mapper._right_arm_offset is not None
    mapper.lock_arms()
    assert mapper.left_arm_unlocked is False
    assert mapper.right_arm_unlocked is False
    assert mapper._left_arm_offset is None
    assert mapper._right_arm_offset is None
    out = mapper.update({"buttons": {}, "axes": {}}, dt_s=0.1, left_master=[1.0] * 7, right_master=[-1.0] * 7)
    assert "left_arm" not in out["commands"]
    assert "right_arm" not in out["commands"]


def test_hpu_teleop_daemon_readonly_and_speed_cap() -> None:
    class FakeRobot:
        def __init__(self) -> None:
            self.writes: List[Any] = []

        def set_joint_positions(self, **kwargs: Any) -> str:
            self.writes.append(kwargs)
            return "SUCCESS"

    fake = FakeRobot()
    proc = daemon.TeleopCommandProcessor(robot=fake, readonly=True, max_speed_rad_s=0.10)
    resp = proc.handle({"op": "set_joint_positions", "group": "head", "positions": [0.0, 0.99], "speed_rad_s": 0.08})
    assert resp["ok"] is True
    assert resp["readonly"] is True
    assert resp["executed"] is False
    assert resp["planned"]["positions"] == [0.0, 0.49]  # clamped inside [-0.21, 0.49]
    assert len(fake.writes) == 0

    with pytest.raises(ValueError):
        daemon.validate_max_speed(0.20)
    bad = proc.handle({"op": "set_joint_positions", "group": "head", "positions": [0.0, 0.4], "speed_rad_s": 0.15})
    assert bad["ok"] is False
    assert len(fake.writes) == 0


def test_hpu_teleop_daemon_gripper_signature() -> None:
    class FakeRobot:
        def __init__(self) -> None:
            self.calls: List[Any] = []

        def set_gripper_command(
            self,
            ee: str,
            width_m: float,
            *,
            velocity_mps: float = 0.08,
            effort: float = 10.0,
            is_blocking: bool = False,
        ) -> str:
            self.calls.append((ee, width_m, velocity_mps, effort, is_blocking))
            return "SUCCESS"

    fake = FakeRobot()
    proc = daemon.TeleopCommandProcessor(robot=fake, readonly=False, max_speed_rad_s=0.10)
    resp = proc.handle({"op": "set_gripper", "side": "left", "width_m": 0.05})
    assert resp["ok"] is True
    assert resp["executed"] is True
    assert fake.calls == [("left_gripper", 0.05, 0.08, 10.0, False)]


def test_tm01_chassis_mapper_and_daemon_safety() -> None:
    mapper = Tm01Mapper(
        initial_leg=(0.65, 1.60, 0.95, 0.0, 0.0),
        initial_head=(0.0, 0.35),
        max_speed_rad_s=0.10,
        enable_chassis=True,
    )
    fwd = mapper.update({"buttons": {}, "axes": {"poleR_x": 100.0, "poleR_y": 50.0, "poleL_y": 50.0}}, dt_s=0.1)
    assert abs(fwd["chassis_vel"][0] - 0.12) < 1e-6
    assert abs(fwd["chassis_vel"][1]) < 1e-6
    assert abs(fwd["chassis_vel"][2]) < 1e-6
    bwd = mapper.update({"buttons": {}, "axes": {"poleR_x": 0.0, "poleR_y": 50.0, "poleL_y": 50.0}}, dt_s=0.1)
    assert abs(bwd["chassis_vel"][0] + 0.12) < 1e-6
    rest = mapper.update({"buttons": {}, "axes": {"poleR_x": 50.0, "poleR_y": 50.0, "poleL_y": 50.0}}, dt_s=0.1)
    assert rest["chassis_vel"] == [0.0, 0.0, 0.0]
    est = mapper.update({"buttons": {"key7L": 1}, "axes": {"poleR_x": 100.0}}, dt_s=0.1)
    assert est["estop"] is True
    assert est["chassis_vel"] == [0.0, 0.0, 0.0]

    class FakeBaseRobot:
        def __init__(self) -> None:
            self.vel_calls: List[Any] = []
            self.stops = 0

        def set_base_velocity(self, lin: List[float], ang: List[float], duration_s: float = 0.0) -> str:
            self.vel_calls.append((lin, ang, duration_s))
            return "SUCCESS"

        def stop_base(self) -> str:
            self.stops += 1
            return "SUCCESS"

    disabled_bot = FakeBaseRobot()
    disabled_proc = daemon.TeleopCommandProcessor(robot=disabled_bot, readonly=False, enable_chassis=False)
    bad = disabled_proc.handle({"op": "set_base_velocity", "vx": 0.1, "vy": 0.0, "wz": 0.0})
    assert bad["ok"] is False
    assert disabled_bot.vel_calls == []

    bot = FakeBaseRobot()
    proc = daemon.TeleopCommandProcessor(
        robot=bot, readonly=False, enable_chassis=True, max_linear_mps=0.12, max_angular_rad_s=0.20
    )
    ok = proc.handle({"op": "set_base_velocity", "vx": 0.9, "vy": -0.9, "wz": 1.0})
    assert ok["ok"] is True
    assert ok["executed"] is True
    assert bot.vel_calls == [([0.12, -0.12, 0.0], [0.0, 0.0, 0.2], 0.0)]
    st = proc.handle({"op": "stop_base"})
    assert st["ok"] is True
    assert bot.stops == 1
    proc.handle({"op": "estop"})
    assert bot.stops == 2
