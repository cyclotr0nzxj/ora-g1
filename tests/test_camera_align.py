"""Tests for g1_ora.config and g1_ora.vision.camera_align."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from g1_ora.config import (
    DEFAULT_CONFIG_PATH,
    HeadCameraConfig,
    StationConfig,
    Track1WbcConfig,
    WristCameraConfig,
    load_station_config,
    save_station_config,
)
from g1_ora.vision import (
    G1CameraPipeline,
    HeadCameraAligner,
    HeadFisheyeCalib,
    WristCameraAligner,
    build_head_rectify_maps,
    rectify_coverage_ratio,
)


def _encode_jpeg(bgr: np.ndarray, quality: int = 98) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return bytes(buf)


def test_coverage_ratio_full_at_25_and_30_deg() -> None:
    calib = HeadFisheyeCalib()
    for tilt_deg in (25.0, 30.0):
        stats = rectify_coverage_ratio(
            calib.K,
            calib.D,
            f_new=649.46,
            tilt_down_deg=tilt_deg,
            src_size=(1280, 992),
            out_size=(960, 540),
        )
        assert stats["valid_ratio"] == 1.0
        assert 0.0 <= stats["u_min"] < stats["u_max"] <= 1279.0
        assert 0.0 <= stats["v_min"] < stats["v_max"] <= 991.0

    map1, map2 = build_head_rectify_maps(
        calib.K, calib.D, f_new=649.46, tilt_down_deg=25.0, out_size=(960, 540)
    )
    assert map1.dtype == np.int16
    assert map1.shape == (540, 960, 2)
    assert map2.dtype == np.uint16
    assert map2.shape == (540, 960)


def test_head_aligner_bgr_to_rgb_and_update() -> None:
    aligner = HeadCameraAligner()
    # Solid pure red in BGR is (0, 0, 255)
    bgr_red = np.zeros((992, 1280, 3), dtype=np.uint8)
    bgr_red[:, :, 2] = 255
    rgb_out = aligner.rectify_bgr(bgr_red)
    assert rgb_out.shape == (540, 960, 3)
    assert rgb_out.dtype == np.uint8
    assert np.all(rgb_out[:, :, 0] == 255)
    assert np.all(rgb_out[:, :, 1] == 0)
    assert np.all(rgb_out[:, :, 2] == 0)

    rgb_in = np.zeros((992, 1280, 3), dtype=np.uint8)
    rgb_in[:, :, 0] = 240
    rgb_in[:, :, 1] = 20
    rgb_same = aligner.rectify_rgb(rgb_in)
    assert rgb_same.shape == (540, 960, 3)
    assert np.all(rgb_same[:, :, 0] == 240)
    assert np.all(rgb_same[:, :, 1] == 20)
    assert np.all(rgb_same[:, :, 2] == 0)

    jpeg_out = aligner.rectify_jpeg(_encode_jpeg(bgr_red))
    assert jpeg_out.shape == (540, 960, 3)
    assert jpeg_out.dtype == np.uint8
    assert float(jpeg_out[:, :, 0].mean()) > 240.0
    assert float(jpeg_out[:, :, 2].mean()) < 15.0

    # Verify update() modifies K_new / R_rect and shifts sampled source rows
    r_before = aligner.R_rect.copy()
    aligner.update(f_new=700.0, tilt_down_deg=30.0)
    assert np.isclose(aligner.K_new[0, 0], 700.0, atol=1e-9)
    assert not np.allclose(aligner.R_rect, r_before)

    with pytest.raises(ValueError):
        aligner.update(f_new=-1.0)


@pytest.mark.parametrize("rot_deg", [0, 90, 180, 270])
def test_wrist_aligner_rotations_rgb_and_resize(rot_deg: int) -> None:
    # Use matched pre-rotation aspect so no corner is center-cropped out during rotation check.
    src_h, src_w = (640, 360) if rot_deg in (90, 270) else (360, 640)
    bgr = np.zeros((src_h, src_w, 3), dtype=np.uint8)
    bgr[:, :, 0] = 255  # blue background in BGR
    bgr[0:100, 0:100] = (0, 0, 255)  # pure red patch in top-left corner

    aligner = WristCameraAligner(out_size=(640, 360), rotate_deg=rot_deg)
    rgb = aligner.process_bgr(bgr)
    assert rgb.shape == (360, 640, 3)
    assert rgb.dtype == np.uint8

    # Confirm red channel stays red (BGR->RGB) and lands in the expected rotated corner.
    if rot_deg == 0:
        red_sample = rgb[20, 20]
        blue_sample = rgb[340, 620]
    elif rot_deg == 90:
        red_sample = rgb[20, 620]
        blue_sample = rgb[340, 20]
    elif rot_deg == 180:
        red_sample = rgb[340, 620]
        blue_sample = rgb[20, 20]
    else:  # 270
        red_sample = rgb[340, 20]
        blue_sample = rgb[20, 620]

    assert red_sample[0] == 255 and red_sample[2] == 0
    assert blue_sample[2] == 255 and blue_sample[0] == 0

    # Also verify center-crop/resize from a different input resolution (480x848 and 480x640).
    for h, w in ((480, 640), (480, 848)):
        other = np.full((h, w, 3), (0, 128, 255), dtype=np.uint8)
        out_other = aligner.process_bgr(other)
        assert out_other.shape == (360, 640, 3)
        assert out_other.dtype == np.uint8
        assert out_other[180, 320, 0] == 255 and out_other[180, 320, 2] == 0

    rgb_from_jpeg = aligner.process_jpeg(_encode_jpeg(bgr))
    assert rgb_from_jpeg.shape == (360, 640, 3)
    assert rgb_from_jpeg.dtype == np.uint8

    with pytest.raises(ValueError):
        aligner.update(rotate_deg=45)


def test_pipeline_process_jpegs_and_tabletop_projection() -> None:
    cfg = load_station_config()
    pipe = G1CameraPipeline.from_config(cfg)

    top_bgr = np.zeros((992, 1280, 3), dtype=np.uint8)
    top_bgr[:, :, 2] = 255  # red
    lw_bgr = np.zeros((360, 640, 3), dtype=np.uint8)
    lw_bgr[:, :, 1] = 255  # green
    rw_bgr = np.zeros((480, 848, 3), dtype=np.uint8)
    rw_bgr[:, :, 0] = 255  # blue

    outs = pipe.process_jpegs([_encode_jpeg(top_bgr), _encode_jpeg(lw_bgr), _encode_jpeg(rw_bgr)])
    assert len(outs) == 3
    assert outs[0].shape == (540, 960, 3)
    assert outs[1].shape == (360, 640, 3)
    assert outs[2].shape == (360, 640, 3)
    assert outs[0][:, :, 0].mean() > 240.0
    assert outs[1][:, :, 1].mean() > 240.0
    assert outs[2][:, :, 2].mean() > 240.0

    # Construct a realistic head optical camera pose in base_link:
    # camera sits at (0.10, 0.0, 1.32), optical +Z pitched 25 deg below horizontal toward +X.
    # Base optical frame aligned with horizontal forward: +X_opt = -Y_base (right), +Y_opt = -Z_base (down), +Z_opt = +X_base (fwd).
    R_base_from_opt_horiz = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    pitch = math.radians(-25.0)  # R_x(-25°) tilts optical +Z downward (+Y_opt = -Z_base)
    R_x_pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(pitch), -math.sin(pitch)],
            [0.0, math.sin(pitch), math.cos(pitch)],
        ],
        dtype=np.float64,
    )
    T_base_from_cam_opt = np.eye(4, dtype=np.float64)
    T_base_from_cam_opt[:3, :3] = R_base_from_opt_horiz @ R_x_pitch
    T_base_from_cam_opt[:3, 3] = np.array([0.10, 0.0, 1.32], dtype=np.float64)

    table_corners = np.array(
        [
            [0.45, 0.25, 0.72],
            [0.45, -0.25, 0.72],
            [0.75, 0.25, 0.72],
            [0.75, -0.25, 0.72],
        ],
        dtype=np.float64,
    )
    behind_cam = np.array([[-0.50, 0.0, 1.32]], dtype=np.float64)
    pts = np.vstack([table_corners, behind_cam])

    proj = pipe.project_base_points_to_top(pts, T_base_from_cam_opt)
    assert proj.shape == (5, 3)
    assert np.all(proj[:4, 2] == 1.0)
    assert np.all((proj[:4, 0] >= 0.0) & (proj[:4, 0] < 960.0))
    assert np.all((proj[:4, 1] >= 0.0) & (proj[:4, 1] < 540.0))
    # Point at +Y_base (robot's left) projects left of image center (u < 480)
    assert proj[0, 0] < 480.0 < proj[1, 0]
    # Closer corners (x=0.45) appear lower in the image (larger v) than farther corners (x=0.75)
    assert proj[0, 1] > proj[2, 1]
    # Point behind camera is marked out of bounds with NaN pixel coordinates
    assert proj[4, 2] == 0.0
    assert np.all(np.isnan(proj[4, :2]))

    # Cross-check projected pixel against raw fisheye remap coordinates
    u_r, v_r = int(round(proj[0, 0])), int(round(proj[0, 1]))
    map_u, map_v = cv2.fisheye.initUndistortRectifyMap(
        pipe.top.calib.K,
        pipe.top.calib.D,
        pipe.top.R_rect,
        pipe.top.K_new,
        pipe.top.calib.out_size,
        cv2.CV_32FC1,
    )
    p_cam0 = np.linalg.inv(T_base_from_cam_opt) @ np.append(table_corners[0], 1.0)
    uv_dist = cv2.fisheye.distortPoints(
        np.array([[[p_cam0[0] / p_cam0[2], p_cam0[1] / p_cam0[2]]]], dtype=np.float64),
        pipe.top.calib.K,
        pipe.top.calib.D,
    )[0, 0]
    assert np.hypot(map_u[v_r, u_r] - uv_dist[0], map_v[v_r, u_r] - uv_dist[1]) < 2.0

    pipe.set_head_rectify(f_new=680.0, tilt_down_deg=28.0)
    pipe.set_wrist_rotation(left_deg=90, right_deg=180)
    assert np.isclose(pipe.top.K_new[0, 0], 680.0)
    assert pipe.left_wrist.rotate_deg == 90
    assert pipe.right_wrist.rotate_deg == 180


def test_station_config_defaults_and_round_trip(tmp_path: Path) -> None:
    assert DEFAULT_CONFIG_PATH.name == "g1_station.json"
    assert DEFAULT_CONFIG_PATH.is_file()
    station_json = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))

    cfg = load_station_config()
    assert isinstance(cfg, StationConfig)
    assert isinstance(cfg.head_camera, HeadCameraConfig)
    assert isinstance(cfg.wrist_camera, WristCameraConfig)
    assert isinstance(cfg.track1_wbc, Track1WbcConfig)

    assert cfg.hpu_url == "tcp://192.168.1.88:8780"
    assert cfg.track == "track2"
    assert cfg.readonly is True
    assert cfg.leg_profile == "raised"
    # Real-station calibration is read from JSON and can differ from simulation defaults.
    assert cfg.leg_profiles == station_json["leg_profiles"]
    assert cfg.head_q == station_json["head_q"]
    assert cfg.z_table_g1 == station_json["z_table_g1"]
    assert cfg.delta_t == station_json["delta_t"]
    assert cfg.t_tcp_to_grasp_offset == [0.026, 0.0, 0.0]
    assert cfg.home_profiles == station_json["home_profiles"]

    assert cfg.head_camera.width == 1280
    assert cfg.head_camera.height == 992
    assert cfg.head_camera.f_new == 649.46
    assert cfg.head_camera.tilt_down_deg == station_json["head_camera"]["tilt_down_deg"]
    assert cfg.head_camera.out_width == 960
    assert cfg.head_camera.out_height == 540
    assert cfg.wrist_camera.out_width == 640
    assert cfg.wrist_camera.out_height == 360
    assert cfg.wrist_camera.left_rotate_deg == 0
    assert cfg.wrist_camera.right_rotate_deg == 0
    assert cfg.track1_wbc.ee_frames == [
        "left_arm_end_effector_mount_link",
        "right_arm_end_effector_mount_link",
    ]
    assert cfg.track1_wbc.reference_frames == ["world", "world"]
    assert cfg.track1_wbc.require_wbc_poses_nonempty is True
    assert cfg.guardrails["z_margin"] == 0.050
    assert cfg.guardrails["max_tcp_step_m"] == 0.015
    assert cfg.guardrails["max_joint_step_rad"] == station_json["guardrails"]["max_joint_step_rad"]
    assert cfg.guardrails["workspace_x_max"] == 0.78
    assert cfg.guardrails["workspace_y_abs"] == 0.58
    assert cfg.guardrails["workspace_z_max"] == 1.35

    # Round-trip save/load with modified fields
    cfg.track = "track1"
    cfg.readonly = False
    cfg.head_camera.tilt_down_deg = 28.5
    cfg.wrist_camera.left_rotate_deg = 90
    cfg.wrist_camera.right_rotate_deg = 270
    cfg.guardrails["z_margin"] = 0.025

    out_path = tmp_path / "nested" / "station_copy.json"
    written = save_station_config(cfg, out_path)
    assert written == out_path.resolve()
    raw = json.loads(written.read_text(encoding="utf-8"))
    assert raw["track"] == "track1"

    reloaded = load_station_config(written)
    assert reloaded == cfg


def test_off_center_principal_point_backward_compat_and_yam_box_preset() -> None:
    calib_default = HeadFisheyeCalib()
    aligner_default = HeadCameraAligner(calib_default)
    assert aligner_default.calib.cx_new is None
    assert aligner_default.calib.cy_new is None
    np.testing.assert_allclose(aligner_default.K_new[0:2, 2], [480.0, 270.0], atol=1e-12)

    m1_def, m2_def = build_head_rectify_maps(
        calib_default.K, calib_default.D, f_new=649.46, tilt_down_deg=25.0, out_size=(960, 540)
    )
    m1_exp, m2_exp = build_head_rectify_maps(
        calib_default.K,
        calib_default.D,
        f_new=649.46,
        tilt_down_deg=25.0,
        out_size=(960, 540),
        cx_new=480.0,
        cy_new=270.0,
    )
    np.testing.assert_array_equal(m1_def, m1_exp)
    np.testing.assert_array_equal(m2_def, m2_exp)

    # YAM yam_box crop [160, 180, 960, 540] from 1280x720 -> (cx_new=480, cy_new=180)
    # Safe tilt_down_deg=23.5 and max tilt_down_deg=23.8 both keep valid_ratio == 1.0 (zero black borders)
    for tilt_deg in (23.5, 23.8):
        stats = rectify_coverage_ratio(
            calib_default.K,
            calib_default.D,
            f_new=649.46,
            tilt_down_deg=tilt_deg,
            src_size=(1280, 992),
            out_size=(960, 540),
            cx_new=480.0,
            cy_new=180.0,
        )
        assert stats["valid_ratio"] == 1.0
        assert 0.0 <= stats["u_min"] < stats["u_max"] <= 1279.0
        assert 0.0 <= stats["v_min"] < stats["v_max"] <= 991.0

    # At tilt_down_deg=30.0 with cy_new=180.0, the bottom edge exceeds source height (valid_ratio < 1.0)
    stats_clip = rectify_coverage_ratio(
        calib_default.K,
        calib_default.D,
        f_new=649.46,
        tilt_down_deg=30.0,
        src_size=(1280, 992),
        out_size=(960, 540),
        cx_new=480.0,
        cy_new=180.0,
    )
    assert stats_clip["valid_ratio"] < 1.0
    assert stats_clip["v_max"] > 991.0

    # Verify HeadCameraAligner stores, updates, and uses off-center (cx_new, cy_new)
    calib_yam = HeadFisheyeCalib(tilt_down_deg=23.5, cx_new=480.0, cy_new=180.0)
    aligner_yam = HeadCameraAligner(calib_yam)
    np.testing.assert_allclose(aligner_yam.K_new[0:2, 2], [480.0, 180.0], atol=1e-12)
    assert aligner_yam.coverage()["valid_ratio"] == 1.0

    aligner_yam.update(tilt_down_deg=23.8, cx_new=475.0, cy_new=185.0)
    np.testing.assert_allclose(aligner_yam.K_new[0:2, 2], [475.0, 185.0], atol=1e-12)
    assert aligner_yam.calib.tilt_down_deg == 23.8
    assert aligner_yam.coverage()["valid_ratio"] == 1.0

    with pytest.raises(ValueError):
        HeadFisheyeCalib(cx_new=float("nan"))
    with pytest.raises(ValueError):
        aligner_yam.update(cy_new=float("inf"))


def test_off_center_projection_matches_fisheye_distort_points() -> None:
    calib = HeadFisheyeCalib(f_new=649.46, tilt_down_deg=23.5, cx_new=480.0, cy_new=180.0)
    pipe = G1CameraPipeline(head_calib=calib)

    R_base_from_opt_horiz = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=np.float64,
    )
    pitch = math.radians(-29.26)  # ~ head_joint2=0.46 rad + mount -2.9 deg
    R_x_pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(pitch), -math.sin(pitch)],
            [0.0, math.sin(pitch), math.cos(pitch)],
        ],
        dtype=np.float64,
    )
    T_base_from_cam_opt = np.eye(4, dtype=np.float64)
    T_base_from_cam_opt[:3, :3] = R_base_from_opt_horiz @ R_x_pitch
    T_base_from_cam_opt[:3, 3] = np.array([0.2309, 0.0, 1.5626], dtype=np.float64)

    table_pt = np.array([[0.60, 0.0, 0.75]], dtype=np.float64)
    proj = pipe.project_base_points_to_top(table_pt, T_base_from_cam_opt)
    assert proj[0, 2] == 1.0
    u_r, v_r = int(round(proj[0, 0])), int(round(proj[0, 1]))
    assert 0 <= u_r < 960 and 0 <= v_r < 540

    map_u, map_v = cv2.fisheye.initUndistortRectifyMap(
        pipe.top.calib.K,
        pipe.top.calib.D,
        pipe.top.R_rect,
        pipe.top.K_new,
        pipe.top.calib.out_size,
        cv2.CV_32FC1,
    )
    p_cam0 = np.linalg.inv(T_base_from_cam_opt) @ np.append(table_pt[0], 1.0)
    uv_dist = cv2.fisheye.distortPoints(
        np.array([[[p_cam0[0] / p_cam0[2], p_cam0[1] / p_cam0[2]]]], dtype=np.float64),
        pipe.top.calib.K,
        pipe.top.calib.D,
    )[0, 0]
    assert np.hypot(map_u[v_r, u_r] - uv_dist[0], map_v[v_r, u_r] - uv_dist[1]) < 2.0


def test_loader_galbot_g1_and_cli_head_principal_point(tmp_path: Path) -> None:
    from g1_ora.adapters.galbot_g1 import _build_camera_pipeline
    from scripts.run_g1_station import parse_args

    # 1. Config round-trip with explicit cx_new/cy_new and with omitted keys (backward compat)
    cfg = load_station_config()
    assert cfg.head_camera.cx_new is None
    assert cfg.head_camera.cy_new is None

    cfg.head_camera.tilt_down_deg = 23.5
    cfg.head_camera.cx_new = 480.0
    cfg.head_camera.cy_new = 180.0
    out_path = tmp_path / "yam_head.json"
    save_station_config(cfg, out_path)
    reloaded = load_station_config(out_path)
    assert reloaded.head_camera.cx_new == 480.0
    assert reloaded.head_camera.cy_new == 180.0

    # Validation rejects non-finite principal point
    raw_bad = json.loads(out_path.read_text(encoding="utf-8"))
    raw_bad["head_camera"]["cy_new"] = "NaN"
    bad_path = tmp_path / "bad_head.json"
    bad_path.write_text(json.dumps(raw_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="cy_new"):
        load_station_config(bad_path)

    # 2. galbot_g1._build_camera_pipeline wires yam_box and scales proportionally for yam profile
    pipe_box = _build_camera_pipeline(reloaded, camera_profile="yam_box")
    np.testing.assert_allclose(pipe_box.top.K_new[0:2, 2], [480.0, 180.0], atol=1e-12)

    pipe_box_ovr = _build_camera_pipeline(
        reloaded,
        camera_profile="yam_box",
        head_tilt_deg=23.8,
        head_cx=470.0,
        head_cy=190.0,
    )
    assert pipe_box_ovr.top.calib.tilt_down_deg == 23.8
    np.testing.assert_allclose(pipe_box_ovr.top.K_new[0:2, 2], [470.0, 190.0], atol=1e-12)

    pipe_yam = _build_camera_pipeline(reloaded, camera_profile="yam")
    assert pipe_yam.top.calib.out_size == (512, 320)
    np.testing.assert_allclose(
        pipe_yam.top.K_new[0:2, 2],
        [480.0 * (512.0 / 960.0), 180.0 * (320.0 / 540.0)],
        atol=1e-9,
    )

    # When cx_new/cy_new are None in config, yam profile stays centered
    cfg_centered = load_station_config()
    cfg_centered.head_camera.cx_new = None
    cfg_centered.head_camera.cy_new = None
    pipe_yam_centered = _build_camera_pipeline(cfg_centered, camera_profile="yam")
    np.testing.assert_allclose(pipe_yam_centered.top.K_new[0:2, 2], [256.0, 160.0], atol=1e-9)

    # 3. CLI overrides in scripts/run_g1_station.py
    args_def = parse_args([])
    assert args_def.head_cx is None
    assert args_def.head_cy is None
    args_ovr = parse_args(["--head-tilt-deg", "23.5", "--head-cx", "480", "--head-cy", "180"])
    assert args_ovr.head_tilt_deg == 23.5
    assert args_ovr.head_cx == 480.0
    assert args_ovr.head_cy == 180.0


def test_projection_validation_detects_principal_point_bias():
    pipeline = G1CameraPipeline()
    points = np.array([[-.1, -.1, 1.], [.1, -.1, 1.], [-.1, .1, 1.], [.1, .1, 1.]])
    # Identity rectification isolates the principal point.
    pipeline.set_head_rectify(tilt_down_deg=0.)
    transform = np.eye(4)
    pixels = pipeline.project_base_points_to_top(points, transform)[:, :2]
    assert pipeline.validate_top_projection(points, pixels, transform)["rmse_px"] < 1e-9
    pipeline.set_head_rectify(cy_new=180.)
    check = pipeline.validate_top_projection(points, pixels, transform)
    assert check["mean_bias_px"] == pytest.approx([0., -90.])
