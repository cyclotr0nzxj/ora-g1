"""Black-box acceptance tests for g1_ora.kinematics.frame_align."""

from __future__ import annotations

import numpy as np
import pytest

from g1_ora.kinematics import (
    T_TCP_TO_GRASP_OFFSET as PKG_T_TCP_TO_GRASP_OFFSET,
    grasp_pose_to_mount_pose as pkg_grasp_pose_to_mount_pose,
)
from g1_ora.kinematics.frame_align import (
    DELTA_T_DEFAULT,
    MJ_GRIP_CLOSED,
    MJ_GRIP_OPEN,
    R_G1_TCP_FROM_YAM_GRASP,
    SDK_GRIP_WIDTH_MAX,
    T_MOUNT_TO_TCP_OFFSET,
    T_TCP_TO_GRASP_OFFSET,
    decode_action_chunk,
    decode_action_row,
    encode_state20,
    grasp_pose_to_mount_pose,
    mujoco_grip_to_ora,
    ora_grip_to_mujoco,
    ora_grip_to_sdk_width,
    rot6d_to_rotmat,
    rotmat_to_rot6d,
    sdk_width_to_ora_grip,
    stationary_arm_mask,
    tcp_pose_to_mount_pose,
)
from ora.robot.controllers import EefPoseController


def _random_so3(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    q = q * d
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return q


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def test_frame_constants_are_proper() -> None:
    np.testing.assert_allclose(DELTA_T_DEFAULT, np.array([-0.10, 0.0, 0.06]), atol=1e-12)
    np.testing.assert_allclose(R_G1_TCP_FROM_YAM_GRASP @ R_G1_TCP_FROM_YAM_GRASP.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R_G1_TCP_FROM_YAM_GRASP), 1.0, atol=1e-12)
    np.testing.assert_allclose(T_MOUNT_TO_TCP_OFFSET, np.array([0.14646, 0.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(T_TCP_TO_GRASP_OFFSET, np.array([0.026, 0.0, 0.0]), atol=1e-12)
    assert PKG_T_TCP_TO_GRASP_OFFSET is T_TCP_TO_GRASP_OFFSET
    assert pkg_grasp_pose_to_mount_pose is grasp_pose_to_mount_pose


def test_rot6d_roundtrip_and_gram_schmidt_so3() -> None:
    rng = np.random.default_rng(42)
    for _ in range(25):
        r = _random_so3(rng)
        r6 = rotmat_to_rot6d(r)
        assert r6.shape == (6,)
        r_rec = rot6d_to_rotmat(r6)
        np.testing.assert_allclose(r_rec, r, atol=1e-12)
        np.testing.assert_allclose(r_rec @ r_rec.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(r_rec), 1.0, atol=1e-12)

    # Arbitrary non-unit non-orthogonal 6D batch -> valid SO(3)
    raw = np.array([[2.0, 0.0, 0.0, 1.0, 3.0, 0.0], [0.0, -5.0, 1.0, 2.0, 0.0, 4.0]])
    mats = rot6d_to_rotmat(raw)
    assert mats.shape == (2, 3, 3)
    for m in mats:
        np.testing.assert_allclose(m @ m.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(m), 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "bad_rot6d",
    [
        np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 2.0, 3.0, 2.0, 4.0, 6.0]),
        np.array([1.0, 0.0, 0.0, -1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 1.0, 1e-14, 0.0]),
        np.array([np.nan, 0.0, 0.0, 0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0, np.inf, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0, 1.0]),
    ],
)
def test_rot6d_to_rotmat_rejects_invalid_inputs(bad_rot6d: np.ndarray) -> None:
    with pytest.raises(ValueError):
        rot6d_to_rotmat(bad_rot6d)


def test_encode_state20_and_decode_action_row_zero_delta_roundtrip() -> None:
    rng = np.random.default_rng(7)
    r6_id = rotmat_to_rot6d(np.eye(3))
    for _ in range(20):
        p_l = rng.uniform([0.35, 0.05, 0.75], [0.75, 0.40, 1.15])
        p_r = rng.uniform([0.35, -0.40, 0.75], [0.75, -0.05, 1.15])
        r_l = _random_so3(rng)
        r_r = _random_so3(rng)
        g_l = float(rng.uniform(0.0, 1.0))
        g_r = float(rng.uniform(0.0, 1.0))

        anchor20 = encode_state20(p_l, r_l, g_l, p_r, r_r, g_r)
        assert anchor20.shape == (20,)
        assert anchor20.dtype == np.float32

        zero_action = np.concatenate(
            [np.zeros(3), r6_id, [g_l], np.zeros(3), r6_id, [g_r]]
        )
        (pl_out, rl_out, gl_out), (pr_out, rr_out, gr_out) = decode_action_row(
            zero_action, anchor20
        )

        assert np.linalg.norm(pl_out - p_l) < 1e-5
        assert np.linalg.norm(pr_out - p_r) < 1e-5
        assert np.linalg.norm(rl_out - r_l) < 1e-5
        assert np.linalg.norm(rr_out - r_r) < 1e-5
        assert abs(gl_out - g_l) < 1e-5
        assert abs(gr_out - g_r) < 1e-5


def test_decode_action_row_uses_world_frame_left_multiplication() -> None:
    p_l = np.array([0.60, 0.20, 0.85])
    p_r = np.array([0.60, -0.20, 0.85])
    # Choose non-identity G1 TCP rotations so left vs right multiplication differs
    r_l = _rot_x(0.7) @ _rot_z(0.5)
    r_r = _rot_x(-0.4) @ _rot_z(-0.8)
    anchor20 = encode_state20(p_l, r_l, 0.2, p_r, r_r, 0.8)

    d_p_l = np.array([0.05, -0.02, 0.03])
    d_p_r = np.array([-0.03, 0.04, -0.01])
    d_r_l = _rot_z(0.35)
    d_r_r = _rot_x(0.45)

    action = np.concatenate(
        [d_p_l, rotmat_to_rot6d(d_r_l), [0.4], d_p_r, rotmat_to_rot6d(d_r_r), [0.6]]
    )
    (pl_out, rl_out, gl_out), (pr_out, rr_out, gr_out) = decode_action_row(action, anchor20)

    r_yam_l = r_l @ R_G1_TCP_FROM_YAM_GRASP
    r_yam_r = r_r @ R_G1_TCP_FROM_YAM_GRASP
    expected_rl = (d_r_l @ r_yam_l) @ R_G1_TCP_FROM_YAM_GRASP.T
    expected_rr = (d_r_r @ r_yam_r) @ R_G1_TCP_FROM_YAM_GRASP.T
    wrong_right_mul_l = (r_yam_l @ d_r_l) @ R_G1_TCP_FROM_YAM_GRASP.T

    np.testing.assert_allclose(pl_out, p_l + d_p_l, atol=1e-5)
    np.testing.assert_allclose(pr_out, p_r + d_p_r, atol=1e-5)
    np.testing.assert_allclose(rl_out, expected_rl, atol=1e-5)
    np.testing.assert_allclose(rr_out, expected_rr, atol=1e-5)
    assert np.linalg.norm(rl_out - wrong_right_mul_l) > 0.05
    assert np.isclose(gl_out, 0.4, atol=1e-6)
    assert np.isclose(gr_out, 0.6, atol=1e-6)


def test_decode_action_chunk_uses_immutable_anchor_non_accumulating() -> None:
    anchor20 = encode_state20(
        np.array([0.60, 0.22, 0.85]),
        np.eye(3),
        0.0,
        np.array([0.60, -0.22, 0.85]),
        np.eye(3),
        0.0,
    )
    anchor_copy = anchor20.copy()
    d_r = _rot_z(0.1)
    row = np.concatenate(
        [
            np.array([0.02, 0.0, 0.0]),
            rotmat_to_rot6d(d_r),
            [0.3],
            np.array([0.0, -0.02, 0.01]),
            rotmat_to_rot6d(np.eye(3)),
            [0.7],
        ]
    )
    chunk = np.tile(row, (5, 1))
    goals = decode_action_chunk(chunk, anchor20)
    assert len(goals) == 5
    np.testing.assert_array_equal(anchor20, anchor_copy)

    # Identical rows in a chunk must decode to identical poses (no step accumulation)
    ref_l, ref_r = goals[0]
    for (p_l, r_l, g_l), (p_r, r_r, g_r) in goals[1:]:
        np.testing.assert_allclose(p_l, ref_l[0], atol=1e-12)
        np.testing.assert_allclose(r_l, ref_l[1], atol=1e-12)
        assert g_l == ref_l[2]
        np.testing.assert_allclose(p_r, ref_r[0], atol=1e-12)
        np.testing.assert_allclose(r_r, ref_r[1], atol=1e-12)
        assert g_r == ref_r[2]

    # Invalid chunk shapes/values raise ValueError
    with pytest.raises(ValueError):
        decode_action_chunk(np.zeros((0, 20)), anchor20)
    with pytest.raises(ValueError):
        decode_action_chunk(np.zeros((5, 19)), anchor20)
    bad = chunk.copy()
    bad[2, 0] = np.nan
    with pytest.raises(ValueError):
        decode_action_chunk(bad, anchor20)


@pytest.mark.parametrize("g_ora", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_gripper_conversions_roundtrip(g_ora: float) -> None:
    q_mj = ora_grip_to_mujoco(g_ora)
    assert MJ_GRIP_OPEN - 1e-12 <= q_mj <= MJ_GRIP_CLOSED + 1e-12
    assert np.isclose(mujoco_grip_to_ora(q_mj), g_ora, atol=1e-12)

    w_sdk = ora_grip_to_sdk_width(g_ora)
    assert 0.0 <= w_sdk <= SDK_GRIP_WIDTH_MAX + 1e-12
    assert np.isclose(sdk_width_to_ora_grip(w_sdk), g_ora, atol=1e-12)


def test_gripper_endpoints_and_validation() -> None:
    assert np.isclose(ora_grip_to_mujoco(0.0), 0.85, atol=1e-12)
    assert np.isclose(ora_grip_to_mujoco(1.0), 1.703, atol=1e-12)
    assert np.isclose(ora_grip_to_sdk_width(0.0), 0.085, atol=1e-12)
    assert np.isclose(ora_grip_to_sdk_width(1.0), 0.0, atol=1e-12)
    # Clipping out-of-range finite values
    assert np.isclose(ora_grip_to_mujoco(-0.5), 0.85, atol=1e-12)
    assert np.isclose(ora_grip_to_mujoco(1.5), 1.703, atol=1e-12)
    with pytest.raises(ValueError):
        ora_grip_to_mujoco(np.nan)
    with pytest.raises(ValueError):
        sdk_width_to_ora_grip(np.inf)


def test_tcp_pose_to_mount_pose() -> None:
    rng = np.random.default_rng(11)
    p_tcp = np.array([0.65, 0.20, 0.85])
    r_tcp = _random_so3(rng)
    p_mount, r_mount = tcp_pose_to_mount_pose(p_tcp, r_tcp)
    np.testing.assert_allclose(r_mount, r_tcp, atol=1e-12)
    np.testing.assert_allclose(p_mount + r_mount @ T_MOUNT_TO_TCP_OFFSET, p_tcp, atol=1e-12)
    assert np.isclose(np.linalg.norm(p_tcp - p_mount), 0.14646, atol=1e-12)


def test_grasp_pose_to_mount_pose() -> None:
    rng = np.random.default_rng(19)
    p_grasp = np.array([0.54, 0.27, 1.04])
    r_grasp = _random_so3(rng)
    p_mount, r_mount = grasp_pose_to_mount_pose(p_grasp, r_grasp)
    np.testing.assert_allclose(r_mount, r_grasp, atol=1e-12)
    np.testing.assert_allclose(
        p_mount + r_mount @ (T_MOUNT_TO_TCP_OFFSET + T_TCP_TO_GRASP_OFFSET),
        p_grasp,
        atol=1e-12,
    )
    assert np.isclose(np.linalg.norm(p_grasp - p_mount), 0.14646 + 0.026, atol=1e-12)
    p_mount_from_tcp, _ = tcp_pose_to_mount_pose(p_grasp - r_grasp @ T_TCP_TO_GRASP_OFFSET, r_grasp)
    np.testing.assert_allclose(p_mount, p_mount_from_tcp, atol=1e-12)
    with pytest.raises(ValueError):
        grasp_pose_to_mount_pose(np.array([np.nan, 0.0, 1.0]), r_grasp)
    with pytest.raises(ValueError):
        grasp_pose_to_mount_pose(p_grasp, np.eye(2))


def _make_chunk(
    left_dx: float = 0.0,
    right_dx: float = 0.0,
    left_drot: float = 0.0,
    right_drot: float = 0.0,
    left_dgrip: float = 0.0,
    right_dgrip: float = 0.0,
) -> np.ndarray:
    chunk = np.zeros((5, 20), dtype=np.float64)
    for k in range(5):
        frac = k / 4.0
        chunk[k, 0] = frac * left_dx
        chunk[k, 3:9] = rotmat_to_rot6d(_rot_z(frac * left_drot))
        chunk[k, 9] = frac * left_dgrip
        chunk[k, 10] = frac * right_dx
        chunk[k, 13:19] = rotmat_to_rot6d(_rot_z(frac * right_drot))
        chunk[k, 19] = frac * right_dgrip
    return chunk


@pytest.mark.parametrize(
    "chunk,expected",
    [
        (_make_chunk(left_dx=0.0, right_dx=0.05), [True, False]),
        (_make_chunk(left_dx=0.05, right_dx=0.0), [False, True]),
        (_make_chunk(left_dx=0.05, right_dx=0.05), [False, False]),
        (_make_chunk(left_dx=0.0, right_dx=0.0), [False, False]),
        # Gripper motion on stationary arm does not disqualify stationary mask
        (_make_chunk(left_dx=0.0, right_dx=0.05, left_dgrip=1.0), [True, False]),
        # Position threshold boundary (0.002 m)
        (_make_chunk(left_dx=0.0019, right_dx=0.05), [True, False]),
        (_make_chunk(left_dx=0.0021, right_dx=0.05), [False, False]),
        # Rotation threshold boundary (1 deg = pi/180 rad)
        (_make_chunk(left_drot=np.deg2rad(0.95), right_dx=0.05), [True, False]),
        (_make_chunk(left_drot=np.deg2rad(1.05), right_dx=0.05), [False, False]),
    ],
)
def test_stationary_arm_mask_parity_with_ora(chunk: np.ndarray, expected: list[bool]) -> None:
    got = stationary_arm_mask(chunk)
    ref = EefPoseController.stationary_arm_mask(chunk)
    assert got.dtype == np.bool_
    assert got.shape == (2,)
    np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(got, np.array(expected, dtype=np.bool_))


def test_stationary_arm_mask_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        stationary_arm_mask(np.zeros((4, 20)))
    with pytest.raises(ValueError):
        EefPoseController.stationary_arm_mask(np.zeros((4, 20)))
