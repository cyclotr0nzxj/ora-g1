"""Black-box acceptance tests for g1_ora.kinematics.ik_7dof."""

from __future__ import annotations

import statistics
import time

import mujoco
import numpy as np
import pytest

from g1_ora.kinematics import (
    G1_HOME_LOW_Q16 as PKG_G1_HOME_LOW_Q16,
    LOW_LEG_Q as PKG_LOW_LEG_Q,
)
from g1_ora.kinematics.frame_align import T_TCP_TO_GRASP_OFFSET, rotmat_to_rot6d
from g1_ora.kinematics.ik_7dof import (
    DEFAULT_HEAD_Q,
    DEFAULT_LEG_Q,
    G1_HOME_LOW_Q16,
    G1_HOME_Q16,
    G1_ZERO_Q16,
    HEAD_JOINTS,
    LEG_JOINTS,
    LOW_LEG_Q,
    FOHChunkPlayer,
    G1ArmIK7DoF,
    QuinticRamp,
    q16_to_q14,
)


@pytest.fixture(scope="module")
def ik_solver() -> G1ArmIK7DoF:
    return G1ArmIK7DoF()


def _rotation_error_rad(r_a: np.ndarray, r_b: np.ndarray) -> float:
    rel = r_a @ r_b.T
    cos_theta = np.clip(0.5 * (np.trace(rel) - 1.0), -1.0, 1.0)
    return float(np.arccos(cos_theta))


def test_isolated_nv7_submodels_fk_parity_with_full_model(ik_solver: G1ArmIK7DoF) -> None:
    assert len(ik_solver.arm_models) == 2
    for arm_model in ik_solver.arm_models:
        assert arm_model.nq == 7
        assert arm_model.nv == 7

    bounds = ik_solver.bounds16
    rng = np.random.default_rng(101)
    data_l = mujoco.MjData(ik_solver.arm_models[0])
    data_r = mujoco.MjData(ik_solver.arm_models[1])
    site_l_id = ik_solver.arm_models[0].site("left_grasp_site").id
    site_r_id = ik_solver.arm_models[1].site("right_grasp_site").id
    tcp_l_id = ik_solver.arm_models[0].body("left_gripper_tcp_link").id
    tcp_r_id = ik_solver.arm_models[1].body("right_gripper_tcp_link").id

    for idx in range(25):
        if idx == 0:
            q16 = G1_HOME_Q16.copy()
        else:
            q16 = rng.uniform(bounds[:, 0], bounds[:, 1])
            q16[7] = 0.0
            q16[15] = 0.0

        (p_full_l, r_full_l), (p_full_r, r_full_r) = ik_solver.tcp_poses(q16)

        data_l.qpos[:] = q16[0:7]
        mujoco.mj_kinematics(ik_solver.arm_models[0], data_l)
        p_sub_l = data_l.site_xpos[site_l_id]
        r_sub_l = data_l.site_xmat[site_l_id].reshape(3, 3)
        p_tcp_sub_l = data_l.xpos[tcp_l_id]
        r_tcp_sub_l = data_l.xmat[tcp_l_id].reshape(3, 3)

        data_r.qpos[:] = q16[8:15]
        mujoco.mj_kinematics(ik_solver.arm_models[1], data_r)
        p_sub_r = data_r.site_xpos[site_r_id]
        r_sub_r = data_r.site_xmat[site_r_id].reshape(3, 3)
        p_tcp_sub_r = data_r.xpos[tcp_r_id]
        r_tcp_sub_r = data_r.xmat[tcp_r_id].reshape(3, 3)

        assert np.linalg.norm(p_full_l - p_sub_l) < 1e-6
        assert np.linalg.norm(p_full_r - p_sub_r) < 1e-6
        assert _rotation_error_rad(r_full_l, r_sub_l) < 1e-6
        assert _rotation_error_rad(r_full_r, r_sub_r) < 1e-6
        np.testing.assert_allclose(p_full_l - p_tcp_sub_l, r_tcp_sub_l @ T_TCP_TO_GRASP_OFFSET, atol=1e-6)
        np.testing.assert_allclose(p_full_r - p_tcp_sub_r, r_tcp_sub_r @ T_TCP_TO_GRASP_OFFSET, atol=1e-6)


def test_locked_leg_head_invariance_and_elbow_bounds(ik_solver: G1ArmIK7DoF) -> None:
    bounds = ik_solver.bounds16
    assert bounds[3, 1] <= -0.25 + 1e-12
    assert bounds[11, 0] >= 0.25 - 1e-12

    (p_l0, r_l0), (p_r0, r_r0) = ik_solver.tcp_poses(G1_HOME_Q16)
    # Also test seeding near elbow extension limits
    bad_seed = G1_HOME_Q16.copy()
    bad_seed[3] = 0.5  # invalid positive left elbow
    bad_seed[11] = -0.5  # invalid negative right elbow
    q_sol, metrics = ik_solver.solve_poses(
        p_l0 + np.array([0.02, -0.02, -0.04]),
        r_l0,
        p_r0 + np.array([0.02, 0.02, -0.04]),
        r_r0,
        seed16=bad_seed,
    )
    assert metrics["converged"] is True
    assert q_sol[3] <= -0.25 + 1e-12
    assert q_sol[11] >= 0.25 - 1e-12

    # Check locked leg & head joints in full_data remain strictly unchanged
    leg_ids = [ik_solver.full_model.jnt_qposadr[ik_solver.full_model.joint(n).id] for n in LEG_JOINTS]
    head_ids = [ik_solver.full_model.jnt_qposadr[ik_solver.full_model.joint(n).id] for n in HEAD_JOINTS]
    ik_solver.encode_q16(q_sol)
    assert float(np.max(np.abs(ik_solver.full_data.qpos[leg_ids] - DEFAULT_LEG_Q))) == 0.0
    assert float(np.max(np.abs(ik_solver.full_data.qpos[head_ids] - DEFAULT_HEAD_Q))) == 0.0


def test_100_random_reachable_tabletop_poses_convergence(ik_solver: G1ArmIK7DoF) -> None:
    bounds = ik_solver.bounds16
    rng = np.random.default_rng(2026)

    # Sample 100 reachable dual-arm tabletop configurations by perturbing around home
    # so both grasp pads stay above the tabletop (z >= 0.738) and in front of the torso.
    targets: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    while len(targets) < 100:
        q_rand = G1_HOME_Q16 + rng.uniform(-0.35, 0.35, size=16)
        q_rand[7] = 0.0
        q_rand[15] = 0.0
        q_rand = np.clip(q_rand, bounds[:, 0], bounds[:, 1])
        (p_l, r_l), (p_r, r_r) = ik_solver.tcp_poses(q_rand)
        if (
            0.35 <= p_l[0] <= 0.82
            and 0.35 <= p_r[0] <= 0.82
            and 0.05 <= p_l[1] <= 0.55
            and -0.55 <= p_r[1] <= -0.05
            and 0.738 <= p_l[2] <= 1.25
            and 0.738 <= p_r[2] <= 1.25
        ):
            targets.append((p_l, r_l, p_r, r_r))

    converged_count = 0
    for p_l, r_l, p_r, r_r in targets:
        q_sol, metrics = ik_solver.solve_poses(p_l, r_l, p_r, r_r, seed16=G1_HOME_Q16)
        assert np.all(np.isfinite(q_sol))
        assert q_sol[3] <= -0.25 + 1e-12
        assert q_sol[11] >= 0.25 - 1e-12

        # Verify against full 33-DoF FK directly
        (p_fk_l, r_fk_l), (p_fk_r, r_fk_r) = ik_solver.tcp_poses(q_sol)
        pos_err = max(float(np.linalg.norm(p_fk_l - p_l)), float(np.linalg.norm(p_fk_r - p_r)))
        rot_err = max(_rotation_error_rad(r_fk_l, r_l), _rotation_error_rad(r_fk_r, r_r))
        assert pos_err < 2e-3
        assert rot_err < 2e-2
        if metrics["converged"]:
            converged_count += 1

    assert converged_count == 100


def test_5row_dual_arm_chunk_plan_latency_and_stationary_mask(ik_solver: G1ArmIK7DoF) -> None:
    anchor20 = ik_solver.encode_q16(G1_HOME_Q16)
    r6_id = rotmat_to_rot6d(np.eye(3))
    actions = np.zeros((5, 20), dtype=np.float64)
    for k in range(5):
        frac = (k + 1) / 5.0
        ck, sk = np.cos(0.05 * frac), np.sin(0.05 * frac)
        actions[k, 0:3] = frac * np.array([0.02, -0.01, -0.02])
        actions[k, 3:9] = rotmat_to_rot6d(np.array([[ck, -sk, 0.0], [sk, ck, 0.0], [0.0, 0.0, 1.0]]))
        actions[k, 9] = 0.2 * frac
        actions[k, 10:13] = frac * np.array([0.015, 0.01, -0.015])
        actions[k, 13:19] = r6_id
        actions[k, 19] = 0.4 * frac

    # Warmup
    knots, stationary, metrics = ik_solver.plan(actions, anchor20, G1_HOME_Q16)
    assert knots.shape == (5, 16)
    assert stationary.shape == (2,)
    assert not stationary[0] and not stationary[1]
    assert metrics["converged"] is True
    assert metrics["max_pos_err_m"] < 2e-3
    assert metrics["max_rot_err_rad"] < 2e-2
    assert np.all(knots[:, 3] <= -0.25 + 1e-12)
    assert np.all(knots[:, 11] >= 0.25 - 1e-12)

    latencies_ms: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        knots, _, _ = ik_solver.plan(actions, anchor20, G1_HOME_Q16)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = statistics.median(latencies_ms)
    assert median_ms < 15.0, f"Median 5-row plan() latency {median_ms:.2f} ms >= 15 ms"


def test_q16_to_q14_wire_format() -> None:
    q14 = q16_to_q14(G1_HOME_Q16)
    assert q14.shape == (14,)
    assert q14.dtype == np.float32
    expected = np.concatenate([G1_HOME_Q16[0:6], [G1_HOME_Q16[7]], G1_HOME_Q16[8:14], [G1_HOME_Q16[15]]])
    np.testing.assert_allclose(q14, expected.astype(np.float32), atol=1e-7)
    assert q16_to_q14(G1_ZERO_Q16).shape == (14,)


def test_foh_chunk_player_interpolation_splicing_underflow_and_stationary() -> None:
    period = 1.0 / 30.0
    bounds = np.tile(np.array([[-3.0, 3.0]]), (16, 1))
    bounds[7] = [0.0, 1.0]
    bounds[15] = [0.0, 1.0]

    start = np.zeros(16, dtype=np.float64)
    # recovery=True bypasses initial QuinticRamp and does 1-period linear blend from rest
    player = FOHChunkPlayer(period, bounds, start, now=0.0, recovery=True, speed=1.0)
    assert player.nq == 0
    assert player.active_identity is None
    assert player.started_once is True

    chunk1 = np.zeros((5, 16), dtype=np.float64)
    for k in range(5):
        chunk1[k, 0] = 0.1 * (k + 1)  # left arm joint 1 ramps 0.1 -> 0.5
        chunk1[k, 8] = -0.1 * (k + 1)  # right arm joint 1 ramps -0.1 -> -0.5
    player.enqueue(1.0, chunk1, ready_at=0.0)
    assert player.nq == 1

    # Sample at t=0 to initiate recovery blend [0, period], then check midpoint
    q_rec0 = player.sample(0.0)
    np.testing.assert_allclose(q_rec0[0], 0.0, atol=1e-9)
    q_mid_rec = player.sample(0.5 * period)
    np.testing.assert_allclose(q_mid_rec[0], 0.05, atol=1e-9)
    np.testing.assert_allclose(q_mid_rec[8], -0.05, atol=1e-9)

    # At t = period, chunk 1 starts playing at row 0
    q_start = player.sample(period)
    assert player.active_identity == 1.0
    assert (1.0, 0, 5, pytest.approx(period)) in player.events
    np.testing.assert_allclose(q_start[0], 0.1, atol=1e-9)

    # Mid-segment FOH linear interpolation between row 0 (0.1) and row 1 (0.2)
    q_mid = player.sample(1.5 * period)
    np.testing.assert_allclose(q_mid[0], 0.15, atol=1e-9)
    np.testing.assert_allclose(q_mid[8], -0.15, atol=1e-9)

    # Advance to row 3 and enqueue chunk 2 before boundary -> seamless splice at row 4 -> chunk2[0]
    chunk2 = np.zeros((5, 16), dtype=np.float64)
    for k in range(5):
        chunk2[k, 0] = 0.6 + 0.1 * k
        chunk2[k, 8] = -0.6 - 0.1 * k
    player.sample(4.0 * period)
    player.enqueue(2.0, chunk2, ready_at=4.0 * period)
    q_splice_mid = player.sample(5.5 * period)
    # Between chunk1[4] (0.5) and chunk2[0] (0.6)
    np.testing.assert_allclose(q_splice_mid[0], 0.55, atol=1e-9)

    # Cross boundary to chunk 2
    q_c2 = player.sample(6.0 * period)
    assert player.active_identity == 2.0
    assert any(ev[0] == 1.0 and ev[1] == 5 and ev[2] == 5 for ev in player.events)
    assert any(ev[0] == 2.0 and ev[1] == 0 and ev[2] == 5 for ev in player.events)
    np.testing.assert_allclose(q_c2[0], 0.6, atol=1e-9)

    # Advance to end of chunk 2 with NO chunk 3 -> underflow extrapolation
    underflows_before = player.underflows
    for step in range(7, 11):
        player.sample(step * period)
    q_extrap = player.sample(10.5 * period)
    assert player.underflows == underflows_before + 1
    # Extrapolates from chunk2[3]=0.9, chunk2[4]=1.0 toward 1.1 at half period => 1.05
    np.testing.assert_allclose(q_extrap[0], 1.05, atol=1e-9)

    # Stationary-arm hold test: right arm moves while left arm is marked stationary
    p_stat = FOHChunkPlayer(period, bounds, start, now=0.0, recovery=False, speed=1.0)
    c_stat = np.zeros((5, 16), dtype=np.float64)
    for k in range(5):
        c_stat[k, 0] = 0.001  # tiny perturbation inside stationary threshold
        c_stat[k, 8] = 0.1 * (k + 1)
    p_stat.enqueue(1.0, c_stat, ready_at=0.0, stationary_arms=(True, False))
    for i in range(1, 20):
        q_s = p_stat.sample(i * 0.01)
        assert abs(q_s[0] - start[0]) < 1e-12
        assert np.all(q_s >= bounds[:, 0] - 1e-12) and np.all(q_s <= bounds[:, 1] + 1e-12)


def test_foh_chunk_player_validation_errors() -> None:
    bounds = np.tile(np.array([[-3.0, 3.0]]), (16, 1))
    with pytest.raises(ValueError):
        FOHChunkPlayer(0.03, bounds, np.zeros(16), now=0.0, speed=0.1)
    with pytest.raises(ValueError):
        FOHChunkPlayer(-0.03, bounds, np.zeros(16), now=0.0)

    player = FOHChunkPlayer(1.0 / 30.0, bounds, np.zeros(16), now=0.0)
    player.enqueue(1.0, np.zeros((5, 16)), ready_at=0.0)
    with pytest.raises(ValueError):
        player.enqueue(1.0, np.zeros((5, 16)), ready_at=0.0)  # non-increasing identity
    with pytest.raises(ValueError):
        player.enqueue(2.0, np.zeros((5, 16)), ready_at=0.0)  # lookahead queue overflow (max 1)


def test_quintic_ramp_smoothness_and_endpoints() -> None:
    start = G1_ZERO_Q16.copy()
    target = G1_HOME_Q16.copy()
    ramp = QuinticRamp(start, target, duration_s=3.0, start_time=10.0)
    assert ramp.duration == 3.0

    q0, done0 = ramp.sample(10.0)
    assert done0 is False
    np.testing.assert_allclose(q0, start, atol=1e-12)

    q_before, done_before = ramp.sample(9.5)
    assert done_before is False
    np.testing.assert_allclose(q_before, start, atol=1e-12)

    q_mid, done_mid = ramp.sample(11.5)
    assert done_mid is False
    np.testing.assert_allclose(q_mid, 0.5 * (start + target), atol=1e-12)

    q_end, done_end = ramp.sample(13.0)
    assert done_end is True
    np.testing.assert_allclose(q_end, target, atol=1e-12)

    # Verify zero velocity at start and end boundaries and smooth monotonic progress
    ts = np.linspace(10.0, 13.0, 301)
    qs = np.stack([ramp.sample(float(t))[0] for t in ts], axis=0)
    dt = ts[1] - ts[0]
    vel = np.diff(qs, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    assert np.max(np.abs(vel[0])) < 1e-3
    assert np.max(np.abs(vel[-1])) < 1e-3
    assert np.all(np.isfinite(acc))
    # Monotonic along every joint from start to target
    diffs = np.diff(qs, axis=0)
    signs = np.sign(target - start)
    for j in range(16):
        if signs[j] != 0.0:
            assert np.all(diffs[:, j] * signs[j] >= -1e-12)


def test_raised_torso_home_pose_and_tabletop_grid_reachability(ik_solver: G1ArmIK7DoF) -> None:
    assert PKG_LOW_LEG_Q is LOW_LEG_Q
    assert PKG_G1_HOME_LOW_Q16 is G1_HOME_LOW_Q16
    np.testing.assert_allclose(DEFAULT_LEG_Q, np.array([0.65, 1.60, 0.95, 0.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(LOW_LEG_Q, np.array([0.25, 0.65, 0.40, 0.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(G1_HOME_Q16[0:7], -G1_HOME_Q16[8:15], atol=1e-12)
    assert G1_HOME_Q16[7] == 0.0 and G1_HOME_Q16[15] == 0.0

    bounds = ik_solver.bounds16
    assert np.all(G1_HOME_Q16 >= bounds[:, 0]) and np.all(G1_HOME_Q16 <= bounds[:, 1])

    (p_l, r_l), (p_r, r_r) = ik_solver.tcp_poses(G1_HOME_Q16)
    np.testing.assert_allclose(p_l, np.array([0.54, 0.27, 1.04]), atol=2e-3)
    np.testing.assert_allclose(p_r, np.array([0.54, -0.27, 1.04]), atol=2e-3)
    pitch_l = float(np.rad2deg(np.arcsin(-r_l[2, 0])))
    yaw_l = float(np.rad2deg(np.arctan2(r_l[1, 0], r_l[0, 0])))
    pitch_r = float(np.rad2deg(np.arcsin(-r_r[2, 0])))
    yaw_r = float(np.rad2deg(np.arctan2(r_r[1, 0], r_r[0, 0])))
    assert 29.0 <= pitch_l <= 33.0 and 29.0 <= pitch_r <= 33.0
    assert -13.0 <= yaw_l <= -11.0 and 11.0 <= yaw_r <= 13.0

    # Round-trip home IK -> FK
    q_home_rt, metrics_h = ik_solver.solve_poses(p_l, r_l, p_r, r_r, seed16=G1_HOME_Q16)
    assert metrics_h["converged"] is True
    assert metrics_h["max_pos_err_m"] < 2e-3

    # Top-down grasp rotation (+X_tcp pointing straight down along -Z_world)
    r_topdown = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    xs = np.linspace(0.46, 0.68, 6)
    ys = np.linspace(-0.02, 0.25, 7)
    for x in xs:
        for y in ys:
            p_goal_l = np.array([x, y, 0.744], dtype=np.float64)
            p_goal_r = np.array([0.54, -0.27, 1.04], dtype=np.float64)
            q_sol, _ = ik_solver.solve_poses(p_goal_l, r_topdown, p_goal_r, r_r, seed16=G1_HOME_Q16)
            (p_fk_l, _), _ = ik_solver.tcp_poses(q_sol)
            el_l, el_r = ik_solver.elbow_positions(q_sol)
            pos_err = float(np.linalg.norm(p_fk_l - p_goal_l))
            assert pos_err < 8e-3, f"Unreachable ({x:.3f}, {y:.3f}): err={pos_err*1e3:.2f} mm"
            assert float(el_l[2]) > 0.90 and float(el_r[2]) > 0.90


def test_foh_chunk_player_gate() -> None:
    period = 1.0 / 30.0
    bounds = np.tile(np.array([[-3.0, 3.0]]), (16, 1))
    bounds[7] = [0.0, 1.0]
    bounds[15] = [0.0, 1.0]

    player = FOHChunkPlayer(period, bounds, np.zeros(16), now=0.0, recovery=True, speed=1.0)
    # Empty idle -> 1
    assert player.gate(0.0) == 1
    assert player.gate(1.0) == 1

    chunk1 = np.zeros((5, 16), dtype=np.float64)
    chunk1[:, 0] = np.linspace(0.1, 0.5, 5)
    player.enqueue(1.0, chunk1, ready_at=0.0)
    # Queued (not active yet) -> 0
    assert player.gate(0.0) == 0

    # Start recovery blend [0, period], then enter chunk1 at t = period (row 0, deadline = 2*period)
    player.sample(0.0)
    player.sample(period)
    assert player.active_identity == 1.0
    assert player.row == 0

    # Mid-chunk (before deadline, and at rows 1..3) -> 0
    assert player.gate(1.5 * period) == 0
    assert player.gate(np.nextafter(2.0 * period, 0.0)) == 0
    assert player.gate(2.0 * period) == 0  # proj_row = 1 < 4
    assert player.gate(3.0 * period) == 0  # proj_row = 2 < 4
    assert player.gate(4.0 * period) == 0  # proj_row = 3 < 4

    # Entering last interval (proj_row = 4 == n - 1) and drained past boundary -> 2
    assert player.gate(5.0 * period) == 2
    assert player.gate(10.0 * period) == 2

    # Advance active chunk to row 3; before last interval gate is 0, at deadline gate is 2
    player.sample(4.0 * period)
    assert player.row == 3
    assert player.gate(4.5 * period) == 0
    assert player.gate(5.0 * period) == 2

    # Enqueue successor chunk2 -> gate returns 0 immediately even in last interval
    chunk2 = np.zeros((5, 16), dtype=np.float64)
    chunk2[:, 0] = np.linspace(0.6, 1.0, 5)
    player.enqueue(2.0, chunk2, ready_at=4.5 * period)
    assert player.gate(5.0 * period) == 0
    assert player.gate(10.0 * period) == 0

    with pytest.raises(ValueError):
        player.gate(np.nan)


def test_update_base_pose_rebuilds_submodels_for_raised_torso() -> None:
    solver = G1ArmIK7DoF()
    (p_l_high, _), (p_r_high, _) = solver.tcp_poses(G1_HOME_Q16)

    solver.update_base_pose(LOW_LEG_Q, DEFAULT_HEAD_Q, home_q16=G1_HOME_LOW_Q16)
    (p_l_low, r_l_low), (p_r_low, r_r_low) = solver.tcp_poses(G1_HOME_LOW_Q16)
    assert p_l_high[2] - p_l_low[2] > 0.05
    assert p_r_high[2] - p_r_low[2] > 0.05

    # Verify rebuilt nv=7 submodel grasp-site FK matches full_model FK within 1e-6 at LOW_LEG_Q
    for arm_idx, arm_slice in enumerate((slice(0, 7), slice(8, 15))):
        sub_data = mujoco.MjData(solver.arm_models[arm_idx])
        sub_data.qpos[:] = G1_HOME_LOW_Q16[arm_slice]
        mujoco.mj_kinematics(solver.arm_models[arm_idx], sub_data)
        site_name = "left_grasp_site" if arm_idx == 0 else "right_grasp_site"
        sub_p = sub_data.site_xpos[int(solver.arm_models[arm_idx].site(site_name).id)]
        full_p = p_l_low if arm_idx == 0 else p_r_low
        np.testing.assert_allclose(sub_p, full_p, atol=1e-6)

    target_l = p_l_low + np.array([0.03, -0.02, -0.03])
    target_r = p_r_low + np.array([0.03, 0.02, -0.03])
    q_sol, metrics = solver.solve_poses(target_l, r_l_low, target_r, r_r_low, seed16=G1_HOME_LOW_Q16)
    assert metrics["converged"] is True
    assert metrics["max_pos_err_m"] < 2e-3

    # Switch back to raised DEFAULT_LEG_Q + G1_HOME_Q16 and verify parity again
    solver.update_base_pose(DEFAULT_LEG_Q, DEFAULT_HEAD_Q, home_q16=G1_HOME_Q16)
    (p_l_back, r_l_back), (p_r_back, r_r_back) = solver.tcp_poses(G1_HOME_Q16)
    np.testing.assert_allclose(p_l_back, p_l_high, atol=1e-6)
    np.testing.assert_allclose(p_r_back, p_r_high, atol=1e-6)
    q_sol2, metrics2 = solver.solve_poses(
        p_l_back + np.array([0.03, -0.02, -0.03]),
        r_l_back,
        p_r_back + np.array([0.03, 0.02, -0.03]),
        r_r_back,
        seed16=G1_HOME_Q16,
    )
    assert metrics2["converged"] is True
    assert metrics2["max_pos_err_m"] < 2e-3
    assert np.all(np.isfinite(q_sol2))


def test_elbow_positions_and_previous16_continuity(ik_solver: G1ArmIK7DoF) -> None:
    el_l, el_r = ik_solver.elbow_positions(G1_HOME_Q16)
    assert el_l.shape == (3,) and el_r.shape == (3,)
    assert np.all(np.isfinite(el_l)) and np.all(np.isfinite(el_r))
    assert float(el_l[2]) > 0.72 + 0.10
    assert float(el_r[2]) > 0.72 + 0.10

    anchor20 = ik_solver.encode_q16(G1_HOME_Q16)
    prev16 = G1_HOME_Q16.copy()
    prev16[0] -= 0.02
    prev16[8] += 0.02
    r6_id = rotmat_to_rot6d(np.eye(3))
    actions = np.zeros((5, 20), dtype=np.float64)
    for k in range(5):
        frac = (k + 1) / 5.0
        actions[k, 0:3] = frac * np.array([0.02, -0.01, -0.02])
        actions[k, 3:9] = r6_id
        actions[k, 10:13] = frac * np.array([0.02, 0.01, -0.02])
        actions[k, 13:19] = r6_id
    knots, _, metrics = ik_solver.plan(actions, anchor20, G1_HOME_Q16, previous16=prev16)
    assert knots.shape == (5, 16)
    assert metrics["converged"] is True
    assert metrics["max_pos_err_m"] < 2e-3
