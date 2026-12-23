"""Unit tests for scripts/calibrate_g1_station.py (strictly read-only)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from g1_ora.config.loader import DEFAULT_CONFIG_PATH, load_station_config  # noqa: E402
from g1_ora.hpu_bridge.backend import MockG1Backend  # noqa: E402
from g1_ora.hpu_bridge.bridge_server import start_bridge_in_thread  # noqa: E402
from scripts import calibrate_g1_station as calib  # noqa: E402


def _copy_config(tmp_path: Path) -> Path:
    dst = tmp_path / "g1_station.json"
    shutil.copy2(DEFAULT_CONFIG_PATH, dst)
    return dst


def test_capture_wbc_home_requires_confirmation(tmp_path, monkeypatch) -> None:
    path = _copy_config(tmp_path)
    original = path.read_bytes()
    backend = MockG1Backend(wbc_ready=True)
    with start_bridge_in_thread(backend=backend, readonly=True, track="track1") as bridge:
        args = ["--mode", "capture-wbc-home", "--config", str(path), "--hpu-url", bridge.url,
                "--profile", "raised", "--samples", "4"]
        assert calib.main(args) == 0
        assert path.read_bytes() == original
        monkeypatch.setattr("builtins.input", lambda _: "cancel")
        assert calib.main(args + ["--write"]) == 1
        assert path.read_bytes() == original
        monkeypatch.setattr("builtins.input", lambda _: "HOME")
        assert calib.main(args + ["--write"]) == 0
        assert not backend.command_log
    cfg = load_station_config(path)
    home = cfg.track1_wbc.home_profiles["raised"]
    for key in ("lee_pose", "ree_pose"):
        np.testing.assert_allclose(home[key], backend.get_state()["wbc_poses"][key])
    assert home["ee_frames"] == cfg.track1_wbc.ee_frames
    assert home["reference_frames"] == cfg.track1_wbc.reference_frames
    assert cfg.home_profiles == json.loads(original)["home_profiles"]
    saved = path.read_bytes()
    with pytest.raises(ValueError, match="Invalid Track 1 Home"):
        calib.update_station_config_json(path, {"track1_wbc": {"home_profiles": {"raised": {"lee_pose": [0]*7}}}})
    assert path.read_bytes() == saved


def test_finger_tip_min_z_below_grasp_pad() -> None:
    cfg = load_station_config(DEFAULT_CONFIG_PATH)
    leg_q = np.asarray(cfg.leg_profiles["raised"], dtype=np.float64)
    head_q = np.asarray(cfg.head_q, dtype=np.float64)
    q16 = np.asarray(cfg.home_profiles["raised"], dtype=np.float64)

    fk = calib.evaluate_kinematics(leg_q, head_q, q16)
    assert fk["left_finger_min_z_m"] < fk["left_grasp_m"][2]
    assert fk["right_finger_min_z_m"] < fk["right_grasp_m"][2]
    assert abs(fk["left_finger_min_z_m"] - fk["right_finger_min_z_m"]) < 1e-3
    assert fk["torso_pos_m"][2] > 1.0
    assert fk["head_pitch_down_deg"] > 20.0


def test_calibrate_status_and_capture_pose_write(tmp_path: Path, capsys) -> None:
    cfg_path = _copy_config(tmp_path)
    backend = MockG1Backend(wbc_ready=False)
    with start_bridge_in_thread(backend=backend, readonly=True, stream_hz=30.0, state_hz=60.0) as bridge:
        rc = calib.main(["--mode", "status", "--hpu-url", bridge.url, "--config", str(cfg_path), "--samples", "4"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "G1 Live Calibration Status" in out
        assert "finger_min_z=" in out

        rc = calib.main(
            [
                "--mode",
                "capture-pose",
                "--hpu-url",
                bridge.url,
                "--config",
                str(cfg_path),
                "--profile",
                "raised",
                "--samples",
                "4",
                "--capture-home",
                "--write",
            ]
        )
        assert rc == 0
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert saved["leg_profile"] == "raised"
        assert len(saved["leg_profiles"]["raised"]) == 5
        assert len(saved["head_q"]) == 2
        assert saved["home_profiles"]["raised"][7] == 0.0
        assert saved["home_profiles"]["raised"][15] == 0.0
        load_station_config(cfg_path)
        assert len(backend.command_log) == 0


def test_calibrate_probe_table_touch_and_tape(tmp_path: Path) -> None:
    cfg_path = _copy_config(tmp_path)
    backend = MockG1Backend(wbc_ready=False)
    with start_bridge_in_thread(backend=backend, readonly=True, stream_hz=30.0, state_hz=60.0) as bridge:
        rc = calib.main(
            [
                "--mode",
                "probe-table",
                "--hpu-url",
                bridge.url,
                "--config",
                str(cfg_path),
                "--arm",
                "left",
                "--samples",
                "4",
                "--write",
            ]
        )
        assert rc == 0
        touch_z = float(load_station_config(cfg_path).z_table_g1)
        assert 0.3 < touch_z < 1.3

        rc = calib.main(
            [
                "--mode",
                "probe-table",
                "--hpu-url",
                bridge.url,
                "--config",
                str(cfg_path),
                "--table-height-m",
                "0.745",
                "--write",
            ]
        )
        assert rc == 0
        assert abs(float(load_station_config(cfg_path).z_table_g1) - 0.745) < 1e-6
        assert len(backend.command_log) == 0


def test_calibrate_sweep_head_view_saves_png_and_updates_tilt(tmp_path: Path) -> None:
    cfg_path = _copy_config(tmp_path)
    save_dir = tmp_path / "sweep"
    backend = MockG1Backend(wbc_ready=False)
    with start_bridge_in_thread(backend=backend, readonly=True, stream_hz=30.0, state_hz=60.0) as bridge:
        rc = calib.main(
            [
                "--mode",
                "sweep-head-view",
                "--hpu-url",
                bridge.url,
                "--config",
                str(cfg_path),
                "--tilts",
                "20,25,30,35",
                "--save-dir",
                str(save_dir),
                "--set-head-tilt",
                "30",
                "--write",
            ]
        )
        assert rc == 0
        img_path = save_dir / "head_view_sweep.png"
        assert img_path.exists()
        img = cv2.imread(str(img_path))
        assert img is not None
        assert img.shape[0] == 1080 and img.shape[1] == 1920
        assert abs(float(load_station_config(cfg_path).head_camera.tilt_down_deg) - 30.0) < 1e-6
        assert len(backend.command_log) == 0
