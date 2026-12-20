"""Unit tests for scripts/g1_pose_helper.py (zero hardware motion)."""

from __future__ import annotations

import ast
import enum
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Dict, List
import xml.etree.ElementTree as ET

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "g1_pose_helper.py"
DEFAULT_CONFIG = REPO_ROOT / "g1_ora" / "config" / "g1_station.json"
G1_MJCF_PATH = Path(
    "/home/galbot/galbot_ws/src/galbot_one_golf_description/mjcf/galbot_one_golf_fixed_base.xml"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("g1_pose_helper", str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g1_pose_helper"] = mod
    spec.loader.exec_module(mod)
    return mod


class FakeControlStatus(enum.Enum):
    SUCCESS = 0
    TIMEOUT = 1
    FAULT = 2
    INVALID_INPUT = 3


class FakeGalbotRobot:
    def __init__(
        self,
        positions: Dict[str, List[float]] | None = None,
        status_to_return: FakeControlStatus = FakeControlStatus.SUCCESS,
        init_return: bool = True,
    ) -> None:
        self.init_calls: List[Any] = []
        self.set_calls: List[Dict[str, Any]] = []
        self.shutdown_calls: List[str] = []
        self._init_return = init_return
        self._status_to_return = status_to_return
        self.positions = positions or {
            "leg": [0.07, 0.23, 0.16, 0.0, 0.0],
            "head": [0.0, 0.10],
            "left_arm": [0.0] * 7,
            "right_arm": [0.0] * 7,
        }

    def init(self, enable_sensor_set=None, enable_sync_mode: bool = False) -> bool:
        self.init_calls.append((enable_sensor_set, enable_sync_mode))
        return self._init_return

    def is_running(self) -> bool:
        return True

    def get_active_controller(self, group_name: str) -> str:
        return f"{group_name}_pvt_ctrl"

    def get_device_information(self) -> Dict[str, str]:
        return {"model": "G1", "serial_number": "TEST"}

    def get_joint_positions(self, joint_groups=None, joint_names=None) -> List[float]:
        assert joint_groups and len(joint_groups) == 1
        return list(self.positions[joint_groups[0]])

    def set_joint_positions(
        self,
        joint_positions,
        joint_groups=(),
        joint_names=(),
        is_blocking=True,
        speed_rad_s=0.2,
        timeout_s=15.0,
    ) -> FakeControlStatus:
        self.set_calls.append(
            {
                "joint_positions": list(joint_positions),
                "joint_groups": list(joint_groups),
                "joint_names": list(joint_names),
                "is_blocking": is_blocking,
                "speed_rad_s": speed_rad_s,
                "timeout_s": timeout_s,
            }
        )
        return self._status_to_return

    def request_shutdown(self) -> None:
        self.shutdown_calls.append("request_shutdown")

    def wait_for_shutdown(self) -> None:
        self.shutdown_calls.append("wait_for_shutdown")

    def destroy(self) -> None:
        self.shutdown_calls.append("destroy")


class FakeSdkModule:
    ControlStatus = FakeControlStatus

    def __init__(self, robot: FakeGalbotRobot) -> None:
        self._robot = robot

    def GalbotRobot(self) -> FakeGalbotRobot:
        return self._robot


def test_python38_ast_and_stdlib_only():
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SCRIPT_PATH), feature_version=(3, 8))

    has_future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )
    assert has_future_annotations

    allowed_roots = {
        "__future__",
        "argparse",
        "importlib",
        "json",
        "math",
        "pathlib",
        "sys",
        "time",
        "typing",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed_roots, f"Unexpected import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            assert node.module.split(".")[0] in allowed_roots, f"Unexpected import: {node.module}"
    assert "galbot_sdk.g1" in source
    # Lazy import only via importlib inside helper function (not top-level)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert "galbot_sdk" not in ast.dump(node)


def test_joint_limits_within_mjcf():
    mod = _load_module()
    assert len(mod.JOINT_LIMITS) == 5 + 2 + 7 + 7
    if not G1_MJCF_PATH.exists():
        pytest.skip(f"G1 MJCF not found at {G1_MJCF_PATH}")

    root = ET.parse(str(G1_MJCF_PATH)).getroot()
    mjcf_ranges = {}
    for j in root.iter("joint"):
        name = j.attrib.get("name", "")
        rng = j.attrib.get("range", "")
        if name in mod.JOINT_LIMITS and rng:
            lo_s, hi_s = rng.split()
            mjcf_ranges[name] = (float(lo_s), float(hi_s))

    assert set(mjcf_ranges.keys()) == set(mod.JOINT_LIMITS.keys())
    for name, (lo, hi) in mod.JOINT_LIMITS.items():
        m_lo, m_hi = mjcf_ranges[name]
        assert lo >= m_lo, f"{name} lower bound {lo} < MJCF {m_lo}"
        assert hi <= m_hi, f"{name} upper bound {hi} > MJCF {m_hi}"


def test_validate_max_speed_and_cli_rejection(capsys):
    mod = _load_module()
    assert mod.validate_max_speed(0.08) == pytest.approx(0.08)
    assert mod.validate_max_speed(0.15) == pytest.approx(0.15)

    for bad in (0.0, -0.05, 0.151, 0.2, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mod.validate_max_speed(bad)

    robot = FakeGalbotRobot()
    rc = mod.main(
        ["--config", str(DEFAULT_CONFIG), "--stage", "head-test", "--max-speed", "0.16"],
        sdk_loader=lambda: FakeSdkModule(robot),
    )
    assert rc == 2
    assert robot.init_calls == []
    assert robot.set_calls == []
    assert "hard safety cap" in capsys.readouterr().err


def test_joint_clamping():
    mod = _load_module()
    clamped, events = mod.clamp_group_positions("leg", [-0.5, 3.0, 2.5, -2.0, 0.3])
    assert clamped == [0.0, 2.55, 2.30, -1.55, 0.15]
    assert len(events) == 5

    clamped_h, events_h = mod.clamp_group_positions("head", [2.0, -1.0])
    assert clamped_h == [1.50, -0.21]
    assert len(events_h) == 2

    clamped_la, events_la = mod.clamp_group_positions(
        "left_arm", [-4.0, 0.0, 0.0, -3.0, 0.0, 1.0, 0.0]
    )
    assert clamped_la[0] == pytest.approx(-3.0043)
    assert clamped_la[3] == pytest.approx(-2.5679)
    assert clamped_la[5] == pytest.approx(0.7353)
    assert len(events_la) == 3

    clamped_ra, events_ra = mod.clamp_group_positions(
        "right_arm", [4.0, 0.0, 0.0, 3.0, 0.0, -1.0, 0.0]
    )
    assert clamped_ra[0] == pytest.approx(3.0043)
    assert clamped_ra[3] == pytest.approx(2.5679)
    assert clamped_ra[5] == pytest.approx(-0.7353)
    assert len(events_ra) == 3


def test_dry_run_default_sends_zero_writes(capsys):
    mod = _load_module()
    cfg = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    robot = FakeGalbotRobot()
    rc = mod.main(
        ["--config", str(DEFAULT_CONFIG), "--stage", "leg-raised"],
        sdk_loader=lambda: FakeSdkModule(robot),
    )
    assert rc == 0
    assert robot.init_calls == [(set(), False)]
    assert robot.set_calls == []
    assert robot.shutdown_calls == ["request_shutdown", "wait_for_shutdown", "destroy"]

    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "dry-run"
    assert out["max_speed_rad_s"] == pytest.approx(0.08)
    assert len(out["steps"]) == 1
    assert out["steps"][0]["group"] == "leg"
    assert out["steps"][0]["target"] == cfg["leg_profiles"]["raised"]
    assert out["steps"][0]["clamped"] == []
    assert out["steps"][0]["executed"] is False
    assert out["steps"][0]["sdk_status"] == "DRY_RUN"


def test_all_stage_targets():
    mod = _load_module()
    cfg = mod.load_config(DEFAULT_CONFIG)
    cur = {
        "leg": [0.07, 0.23, 0.16, 0.0, 0.0],
        "head": [0.1, 0.47],
        "left_arm": [0.0] * 7,
        "right_arm": [0.0] * 7,
    }

    assert mod.build_stage_plan("status", cfg, cur) == []

    p_ht = mod.build_stage_plan("head-test", cfg, cur)
    assert len(p_ht) == 1
    assert p_ht[0]["group"] == "head"
    assert p_ht[0]["target"] == [0.1, 0.49]  # 0.47 + 0.05 = 0.52 clamped to 0.49
    assert len(p_ht[0]["clamped"]) == 1

    p_hd = mod.build_stage_plan("head-down", cfg, cur)
    assert p_hd[0]["group"] == "head"
    assert p_hd[0]["target"] == cfg["head_q"]
    assert p_hd[0]["clamped"] == []

    p_lm = mod.build_stage_plan("leg-mid", cfg, cur)
    assert p_lm[0]["group"] == "leg"
    assert p_lm[0]["target"] == [0.35, 0.90, 0.55, 0.0, 0.0]

    p_lr = mod.build_stage_plan("leg-raised", cfg, cur)
    assert p_lr[0]["group"] == "leg"
    assert p_lr[0]["target"] == cfg["leg_profiles"]["raised"]
    assert p_lr[0]["clamped"] == []

    p_cs = mod.build_stage_plan("crouch-safe", cfg, cur)
    assert p_cs[0]["group"] == "leg"
    assert p_cs[0]["target"] == [0.07, 0.23, 0.16, 0.0, 0.0]

    p_arms_both = mod.build_stage_plan("arms-home", cfg, cur, arm="both")
    assert [s["group"] for s in p_arms_both] == ["left_arm", "right_arm"]
    assert p_arms_both[0]["target"] == cfg["home_profiles"]["raised"][0:7]
    assert p_arms_both[1]["target"] == cfg["home_profiles"]["raised"][8:15]

    p_arms_l = mod.build_stage_plan("arms-home", cfg, cur, arm="left")
    assert [s["group"] for s in p_arms_l] == ["left_arm"]

    p_arms_r = mod.build_stage_plan("arms-home", cfg, cur, arm="right")
    assert [s["group"] for s in p_arms_r] == ["right_arm"]


def test_mock_execute_calls_exact_signature_and_stops_on_failure(capsys):
    mod = _load_module()
    cfg = mod.load_config(DEFAULT_CONFIG)
    robot = FakeGalbotRobot()
    rc = mod.main(
        [
            "--config",
            str(DEFAULT_CONFIG),
            "--stage",
            "arms-home",
            "--arm",
            "both",
            "--max-speed",
            "0.12",
            "--execute",
        ],
        sdk_loader=lambda: FakeSdkModule(robot),
    )
    assert rc == 0
    assert robot.init_calls == [(set(), False)]
    assert len(robot.set_calls) == 2

    c0, c1 = robot.set_calls
    assert c0["joint_groups"] == ["left_arm"]
    assert c0["joint_names"] == []
    assert c0["is_blocking"] is True
    assert c0["speed_rad_s"] == pytest.approx(0.12)
    assert c0["joint_positions"] == pytest.approx(cfg["home_profiles"]["raised"][0:7])
    assert 15.0 <= c0["timeout_s"] <= 60.0

    assert c1["joint_groups"] == ["right_arm"]
    assert c1["joint_names"] == []
    assert c1["is_blocking"] is True
    assert c1["speed_rad_s"] == pytest.approx(0.12)
    assert c1["joint_positions"] == pytest.approx(cfg["home_profiles"]["raised"][8:15])

    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "execute"
    assert all(s["success"] is True and s["sdk_status"] == "SUCCESS" for s in out["steps"])

    # Verify stop-on-failure: right_arm must NOT run if left_arm fails
    fail_robot = FakeGalbotRobot(status_to_return=FakeControlStatus.FAULT)
    rc_fail = mod.main(
        ["--config", str(DEFAULT_CONFIG), "--stage", "arms-home", "--execute"],
        sdk_loader=lambda: FakeSdkModule(fail_robot),
    )
    assert rc_fail == 5
    assert len(fail_robot.set_calls) == 1
    assert fail_robot.set_calls[0]["joint_groups"] == ["left_arm"]
    assert fail_robot.shutdown_calls == ["request_shutdown", "wait_for_shutdown", "destroy"]


def test_status_stage_prints_positions_and_meta(capsys):
    mod = _load_module()
    robot = FakeGalbotRobot()
    rc = mod.main(
        ["--config", str(DEFAULT_CONFIG), "--stage", "status"],
        sdk_loader=lambda: FakeSdkModule(robot),
    )
    assert rc == 0
    assert robot.set_calls == []
    out = json.loads(capsys.readouterr().out)
    assert out["stage"] == "status"
    assert out["meta"]["is_running"] is True
    assert set(out["current_positions"].keys()) == {"leg", "head", "left_arm", "right_arm"}
