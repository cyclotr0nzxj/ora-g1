"""Unit tests for G1 -> YAM D405 wrist RGB-D view reprojection."""

from __future__ import annotations

import numpy as np
import pytest

from g1_ora.vision.wrist_reproject import (
    DEFAULT_WRIST_FOVY_DEG,
    DEFAULT_WRIST_HEIGHT,
    DEFAULT_WRIST_WIDTH,
    CameraIntrinsics,
    WristReprojector,
    benchmark_reprojector,
    derive_g1_to_yam_transform,
    derive_transform_from_hpu_extrinsic,
)


def _pose_mat_to_xyzw(T: np.ndarray) -> list[float]:
    """Convert 4x4 homogeneous transform to [x, y, z, qx, qy, qz, qw]."""
    from scipy.spatial.transform import Rotation

    quat = Rotation.from_matrix(T[:3, :3]).as_quat()  # x, y, z, w
    return T[:3, 3].tolist() + quat.tolist()


def test_mujoco_transform_geometry_and_left_right_symmetry() -> None:
    tf_l = derive_g1_to_yam_transform("left")
    tf_r = derive_g1_to_yam_transform("right")

    for tf in (tf_l, tf_r):
        R = tf.T_yam_cam_from_g1_cam[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)
        assert np.allclose(tf.T_yam_cam_from_g1_cam[3, :], [0.0, 0.0, 0.0, 1.0])
        assert tf.g1_cam_to_grasp_m == pytest.approx(0.21093, abs=1e-3)
        assert tf.yam_cam_to_grasp_m == pytest.approx(0.11964, abs=1e-3)
        assert tf.baseline_m == pytest.approx(0.12959, abs=1e-3)
        assert tf.optical_axis_tilt_diff_deg == pytest.approx(44.90, abs=0.2)
        expected = np.linalg.inv(tf.T_grasp_from_yam_cam) @ tf.T_grasp_from_g1_cam
        assert np.allclose(tf.T_yam_cam_from_g1_cam, expected, atol=1e-9)

    # Left and right arms are mirror-symmetric with identical relative camera transforms.
    assert np.allclose(tf_l.T_yam_cam_from_g1_cam, tf_r.T_yam_cam_from_g1_cam, atol=1e-6)
    assert np.allclose(tf_l.grasp_uv_g1, tf_r.grasp_uv_g1, atol=1e-3)
    assert np.allclose(tf_l.grasp_uv_yam, tf_r.grasp_uv_yam, atol=1e-3)


def test_3d_point_roundtrip_projection_accuracy() -> None:
    tf = derive_g1_to_yam_transform("left")
    k = CameraIntrinsics.from_fovy(DEFAULT_WRIST_WIDTH, DEFAULT_WRIST_HEIGHT, DEFAULT_WRIST_FOVY_DEG)
    reproj = WristReprojector(
        tf.T_yam_cam_from_g1_cam,
        src_intrinsics=k,
        dst_intrinsics=k,
        splat_size=1,
        hole_fill_radius=0,
    )

    rgb = np.zeros((k.height, k.width, 3), dtype=np.uint8)
    depth = np.zeros((k.height, k.width), dtype=np.float32)

    # Test several distinct 3D points in G1 cam frame (including the grasp point).
    p_grasp_g1 = np.linalg.inv(tf.T_grasp_from_g1_cam)[:3, 3]
    pts_g1 = [
        (p_grasp_g1, (255, 0, 0)),
        (p_grasp_g1 + np.array([0.05, -0.02, 0.02]), (0, 255, 0)),
        (p_grasp_g1 + np.array([-0.06, -0.01, 0.05]), (0, 0, 255)),
        (p_grasp_g1 + np.array([0.03, -0.04, -0.02]), (255, 255, 0)),
    ]

    for p_g1, color in pts_g1:
        uv_src = k.project(p_g1)
        us, vs = int(round(uv_src[0])), int(round(uv_src[1]))
        assert 0 <= us < k.width and 0 <= vs < k.height
        # Unproject rounded pixel back to exact 3D point so input matches discrete pixel center
        p_g1_disc = np.array(
            [(us - k.cx) * p_g1[2] / k.fx, (vs - k.cy) * p_g1[2] / k.fy, p_g1[2]],
            dtype=np.float64,
        )
        rgb[vs, us] = color
        depth[vs, us] = float(p_g1_disc[2])

    res = reproj.reproject(rgb, depth)

    for p_g1, color in pts_g1:
        uv_src = k.project(p_g1)
        us, vs = int(round(uv_src[0])), int(round(uv_src[1]))
        p_g1_disc = np.array(
            [(us - k.cx) * p_g1[2] / k.fx, (vs - k.cy) * p_g1[2] / k.fy, p_g1[2]],
            dtype=np.float64,
        )
        p_yam = tf.T_yam_cam_from_g1_cam[:3, :3] @ p_g1_disc + tf.T_yam_cam_from_g1_cam[:3, 3]
        uv_expected = k.project(p_yam)

        ys, xs = np.nonzero(np.all(res.rgb == np.array(color, dtype=np.uint8), axis=-1))
        assert xs.size == 1, f"Expected exactly 1 pixel for color {color}, got {xs.size}"
        err_px = float(np.hypot(xs[0] - uv_expected[0], ys[0] - uv_expected[1]))
        assert err_px <= 1.0, f"Projection error {err_px:.3f} px > 1.0 px"
        assert res.depth[ys[0], xs[0]] == pytest.approx(float(p_yam[2]), abs=1e-4)


def test_zbuffer_occlusion_order_both_raster_directions() -> None:
    # Pure translation along +Z so two rays at different depths collide at exact same pixel.
    k = CameraIntrinsics.from_fovy(160, 120, 58.0)
    T = np.eye(4, dtype=np.float64)
    T[0, 3] = 0.05  # shift camera left by 5 cm -> closer points project further right

    reproj = WristReprojector(T, src_intrinsics=k, dst_intrinsics=k, splat_size=1, hole_fill_radius=0)

    # Target pixel in dst: (u_dst, v_dst) = (100, 60)
    u_dst, v_dst = 100.0, 60.0
    z_near, z_far = 0.25, 0.50

    def _src_pixel_hitting_dst(z: float) -> tuple[int, int]:
        x_dst = (u_dst - k.cx) * z / k.fx
        y_dst = (v_dst - k.cy) * z / k.fy
        x_src = x_dst - T[0, 3]
        y_src = y_dst - T[1, 3]
        u_s = int(round(k.fx * x_src / z + k.cx))
        v_s = int(round(k.fy * y_src / z + k.cy))
        return u_s, v_s

    u_near, v_near = _src_pixel_hitting_dst(z_near)
    u_far, v_far = _src_pixel_hitting_dst(z_far)
    assert u_near != u_far

    # Build a small patch around each source pixel so rounding lands cleanly on (u_dst, v_dst).
    rgb = np.zeros((k.height, k.width, 3), dtype=np.uint8)
    depth = np.zeros((k.height, k.width), dtype=np.float32)
    # Near object: RED, Far object: BLUE
    rgb[v_near - 1 : v_near + 2, u_near - 1 : u_near + 2] = (255, 0, 0)
    depth[v_near - 1 : v_near + 2, u_near - 1 : u_near + 2] = z_near
    rgb[v_far - 1 : v_far + 2, u_far - 1 : u_far + 2] = (0, 0, 255)
    depth[v_far - 1 : v_far + 2, u_far - 1 : u_far + 2] = z_far

    res = reproj.reproject(rgb, depth)
    assert tuple(res.rgb[int(v_dst), int(u_dst)]) == (255, 0, 0)
    assert res.depth[int(v_dst), int(u_dst)] == pytest.approx(z_near, abs=1e-4)

    # Reverse X direction (T[0,3] = -0.05) so near pixel appears in opposite raster order!
    T_rev = np.eye(4, dtype=np.float64)
    T_rev[0, 3] = -0.05
    reproj_rev = WristReprojector(T_rev, src_intrinsics=k, dst_intrinsics=k, splat_size=1, hole_fill_radius=0)
    rgb2 = np.zeros_like(rgb)
    depth2 = np.zeros_like(depth)
    u_n2 = int(round(k.fx * (((u_dst - k.cx) * z_near / k.fx) - T_rev[0, 3]) / z_near + k.cx))
    u_f2 = int(round(k.fx * (((u_dst - k.cx) * z_far / k.fx) - T_rev[0, 3]) / z_far + k.cx))
    rgb2[int(v_dst) - 1 : int(v_dst) + 2, u_n2 - 1 : u_n2 + 2] = (255, 0, 0)
    depth2[int(v_dst) - 1 : int(v_dst) + 2, u_n2 - 1 : u_n2 + 2] = z_near
    rgb2[int(v_dst) - 1 : int(v_dst) + 2, u_f2 - 1 : u_f2 + 2] = (0, 0, 255)
    depth2[int(v_dst) - 1 : int(v_dst) + 2, u_f2 - 1 : u_f2 + 2] = z_far

    res2 = reproj_rev.reproject(rgb2, depth2)
    assert tuple(res2.rgb[int(v_dst), int(u_dst)]) == (255, 0, 0)
    assert res2.depth[int(v_dst), int(u_dst)] == pytest.approx(z_near, abs=1e-4)


def test_invalid_depth_exclude_mask_depth_scale_and_hole_fill() -> None:
    k = CameraIntrinsics.from_fovy(160, 120, 58.0)
    reproj = WristReprojector(np.eye(4), src_intrinsics=k, dst_intrinsics=k, splat_size=1, hole_fill_radius=3)

    rgb = np.full((k.height, k.width, 3), (120, 180, 240), dtype=np.uint8)
    depth = np.full((k.height, k.width), 0.30, dtype=np.float32)

    # All-invalid / zero / NaN / inf / out-of-range case -> clean empty output.
    bad_depth = np.zeros_like(depth)
    bad_depth[0, 0] = np.nan
    bad_depth[0, 1] = np.inf
    bad_depth[0, 2] = -0.5
    bad_depth[0, 3] = 5.0
    empty = reproj.reproject(rgb, bad_depth)
    assert empty.hole_ratio == pytest.approx(1.0)
    assert not np.any(empty.valid_mask)

    # Single-pixel pinhole crack should be filled by 3x3 box filter, while large masked block stays hollow.
    depth[60, 80] = 0.0
    exclude = np.zeros((k.height, k.width), dtype=bool)
    exclude[10:40, 10:40] = True
    res = reproj.reproject(rgb, depth, exclude_mask=exclude)
    assert res.valid_mask[60, 80]
    assert tuple(res.rgb[60, 80]) == (120, 180, 240)
    assert not res.valid_mask[25, 25]

    # uint16 depth in millimeters with depth_scale=0.001 matches float32 meters.
    depth_mm = np.rint(depth * 1000.0).astype(np.uint16)
    res_mm = reproj.reproject(rgb, depth_mm, depth_scale=0.001, exclude_mask=exclude)
    assert np.array_equal(res_mm.valid_mask, res.valid_mask)
    assert np.allclose(res_mm.depth[res.valid_mask], res.depth[res.valid_mask], atol=1e-3)


def test_derive_transform_from_hpu_extrinsic_matches_mujoco() -> None:
    tf_mj = derive_g1_to_yam_transform("left")
    # Put G1 TCP at identity and pass nominal camera pose in TCP frame.
    p_tcp = np.zeros(3, dtype=np.float64)
    R_tcp = np.eye(3, dtype=np.float64)
    from g1_ora.kinematics.frame_align import R_G1_TCP_FROM_YAM_GRASP, T_TCP_TO_GRASP_OFFSET

    T_tcp_grasp = np.eye(4, dtype=np.float64)
    T_tcp_grasp[:3, :3] = R_G1_TCP_FROM_YAM_GRASP
    T_tcp_grasp[:3, 3] = T_TCP_TO_GRASP_OFFSET
    T_tcp_cam = T_tcp_grasp @ tf_mj.T_grasp_from_g1_cam
    tf_ext = derive_transform_from_hpu_extrinsic("left", _pose_mat_to_xyzw(T_tcp_cam), p_tcp, R_tcp)
    assert np.allclose(tf_ext.T_yam_cam_from_g1_cam, tf_mj.T_yam_cam_from_g1_cam, atol=1e-6)


def test_reprojection_latency_sanity() -> None:
    reproj, _tf = WristReprojector.from_mujoco("left", splat_size=2, hole_fill_radius=3)
    stats = benchmark_reprojector(reproj, iters=30, warmup=8)
    # Target < 15 ms/frame on CPU (allow small CI variance on p95, enforce strict median < 15 ms).
    assert stats["median_ms"] < 15.0, f"Median latency too high: {stats}"
    assert 0.0 <= stats["hole_ratio"] < 1.0
    assert 0.0 <= stats["in_frustum_hole_ratio"] < 0.25
