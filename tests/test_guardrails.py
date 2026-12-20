"""Black-box acceptance tests for g1_ora.safety.guardrails."""

from __future__ import annotations

import numpy as np
import pytest

from g1_ora.safety.guardrails import (
    GuardrailConfig,
    SafetyGuardrails,
    WatchdogMonitor,
)


def test_z_floor_clamping_and_strict_rejection() -> None:
    guard = SafetyGuardrails()
    z_floor = guard.config.z_floor  # 0.72 + 0.018 = 0.738
    assert np.isclose(guard.config.z_margin, 0.018, atol=1e-12)
    assert np.isclose(z_floor, 0.738, atol=1e-12)
    assert np.isclose(guard.config.workspace_z_max, 1.45, atol=1e-12)

    outcome = guard.check_tcp_targets(
        np.array([0.60, 0.25, 0.736]),
        np.array([0.60, -0.25, 1.40]),
    )
    assert outcome.accepted is True
    assert outcome.fault_tripped is False
    assert "z_floor_clamp" in outcome.warnings
    assert np.isclose(outcome.p_left[2], z_floor, atol=1e-12)
    assert np.isclose(outcome.p_right[2], 1.40, atol=1e-12)

    strict_guard = SafetyGuardrails(GuardrailConfig(strict_z_floor=True))
    strict_outcome = strict_guard.check_tcp_targets(
        np.array([0.60, 0.25, 0.736]),
        np.array([0.60, -0.25, 0.80]),
    )
    assert strict_outcome.accepted is False
    assert any("z_floor_violation" in r for r in strict_outcome.reasons)


@pytest.mark.parametrize(
    "p_left,p_right,expected_reason",
    [
        # Torso BBox: x < 0.25 and |y| < 0.24
        (np.array([0.23, 0.10, 0.85]), np.array([0.60, -0.25, 0.85]), "left:torso_bbox"),
        (np.array([0.60, 0.25, 0.85]), np.array([0.24, -0.15, 0.85]), "right:torso_bbox"),
        # Workspace bounds: x < 0.22, x > 0.85, |y| > 0.65, z > 1.45
        (np.array([0.20, 0.30, 0.85]), np.array([0.60, -0.25, 0.85]), "left:workspace_fence"),
        (np.array([0.90, 0.25, 0.85]), np.array([0.60, -0.25, 0.85]), "left:workspace_fence"),
        (np.array([0.60, 0.70, 0.85]), np.array([0.60, -0.25, 0.85]), "left:workspace_fence"),
        (np.array([0.60, 0.25, 1.48]), np.array([0.60, -0.25, 0.85]), "left:workspace_fence"),
        # Inter-arm minimum distance (< 0.08 m)
        (np.array([0.60, 0.03, 0.85]), np.array([0.60, -0.03, 0.85]), "inter_arm_collision"),
    ],
)
def test_torso_bbox_workspace_and_inter_arm_rejections(
    p_left: np.ndarray,
    p_right: np.ndarray,
    expected_reason: str,
) -> None:
    guard = SafetyGuardrails()
    outcome = guard.check_tcp_targets(p_left, p_right)
    assert outcome.accepted is False
    assert outcome.fault_tripped is True
    assert expected_reason in outcome.reasons


def test_cartesian_step_clamp_and_fault_trip() -> None:
    guard = SafetyGuardrails()
    p_l_prev = np.array([0.60, 0.25, 0.85])
    p_r_prev = np.array([0.60, -0.25, 0.85])

    # Between 1x (0.05) and 3x (0.15) -> clamped
    out_clamp = guard.check_tcp_targets(
        p_l_prev + np.array([0.10, 0.0, 0.0]),
        p_r_prev,
        p_left_prev=p_l_prev,
        p_right_prev=p_r_prev,
    )
    assert out_clamp.accepted is True
    assert out_clamp.fault_tripped is False
    assert "left:tcp_step_clamp" in out_clamp.warnings
    assert np.isclose(np.linalg.norm(out_clamp.p_left - p_l_prev), 0.05, atol=1e-9)

    # Above 3x (0.15) -> fault tripped
    out_fault = guard.check_tcp_targets(
        p_l_prev + np.array([0.20, 0.0, 0.0]),
        p_r_prev,
        p_left_prev=p_l_prev,
        p_right_prev=p_r_prev,
    )
    assert out_fault.accepted is False
    assert out_fault.fault_tripped is True
    assert "left:tcp_step_fault" in out_fault.reasons


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_nan_inf_rejection_in_tcp_and_joint_guardrails(bad_val: float) -> None:
    guard = SafetyGuardrails()
    bad_p = np.array([0.60, bad_val, 0.85])
    out = guard.check_tcp_targets(bad_p, np.array([0.60, -0.25, 0.85]))
    assert out.accepted is False
    assert out.fault_tripped is True

    bounds = np.tile(np.array([[-3.0, 3.0]]), (16, 1))
    bounds[7] = [0.0, 1.0]
    bounds[15] = [0.0, 1.0]
    q_prev = np.zeros(16)
    q_cmd = np.zeros(16)
    q_cmd[2] = bad_val
    safe_q, warnings, tripped = guard.filter_joint_command(q_prev, q_cmd, bounds)
    assert tripped is True
    assert "nonfinite_joint_command" in warnings
    np.testing.assert_allclose(safe_q, q_prev, atol=1e-12)


def test_dt_scaled_joint_step_clamp_and_3x_fault_trip() -> None:
    guard = SafetyGuardrails()
    bounds = np.tile(np.array([[-3.0, 3.0]]), (16, 1))
    bounds[7] = [0.0, 1.0]
    bounds[15] = [0.0, 1.0]
    q_prev = np.zeros(16)

    # At 30 Hz (dt = 1/30): limit = 0.25 rad, fault > 0.75 rad
    q_clamp_30 = q_prev.copy()
    q_clamp_30[0] = 0.50
    safe_30, warn_30, trip_30 = guard.filter_joint_command(q_prev, q_clamp_30, bounds, dt=1.0 / 30.0)
    assert trip_30 is False
    assert "joint_step_clamp" in warn_30
    assert np.isclose(safe_30[0], 0.25, atol=1e-12)

    q_fault_30 = q_prev.copy()
    q_fault_30[0] = 0.80
    safe_f30, warn_f30, trip_f30 = guard.filter_joint_command(q_prev, q_fault_30, bounds, dt=1.0 / 30.0)
    assert trip_f30 is True
    assert any(w.startswith("joint_step_fault:") for w in warn_f30)
    np.testing.assert_allclose(safe_f30, q_prev, atol=1e-12)

    # At 500 Hz (dt = 0.002): limit = 0.25 * (0.002 / (1/30)) = 0.015 rad, fault > 0.045 rad
    q_clamp_500 = q_prev.copy()
    q_clamp_500[1] = 0.030
    safe_500, warn_500, trip_500 = guard.filter_joint_command(q_prev, q_clamp_500, bounds, dt=0.002)
    assert trip_500 is False
    assert "joint_step_clamp" in warn_500
    assert np.isclose(safe_500[1], 0.015, atol=1e-12)

    q_fault_500 = q_prev.copy()
    q_fault_500[1] = 0.050
    safe_f500, warn_f500, trip_f500 = guard.filter_joint_command(q_prev, q_fault_500, bounds, dt=0.002)
    assert trip_f500 is True
    assert any(w.startswith("joint_step_fault:") for w in warn_f500)
    np.testing.assert_allclose(safe_f500, q_prev, atol=1e-12)


def test_watchdog_monitor_check_health_latch_and_resume() -> None:
    cfg = GuardrailConfig(stale_frame_s=0.25, first_frame_s=1.0, stale_feedback_s=0.10)
    wd = WatchdogMonitor(cfg)
    q_ok = np.zeros(16, dtype=np.float64)

    # Healthy initial tick
    live = wd.check_health(10.0, q_ok, [10.0, 10.0, 10.0], 10.0)
    assert live == {}
    state = wd.fault_state()
    assert state["held"] is False
    assert state["resumable"] is False
    assert state["faults"] == []
    assert state["home"] == "home pose"
    assert state["arms"] == ["left", "right"]

    # Stale camera 1 & non-finite joint feedback -> live faults latched
    q_bad = q_ok.copy()
    q_bad[3] = np.nan
    live = wd.check_health(10.35, q_bad, [10.30, 10.00, 10.30], 10.32)
    assert "joints" in live
    assert "camera_1" in live
    state = wd.fault_state()
    assert state["held"] is True
    assert state["resumable"] is False
    assert state["version"] >= 1
    assert len(state["faults"]) == 2
    for entry in state["faults"]:
        assert isinstance(entry["device"], str)
        assert isinstance(entry["detail"], str)
        assert isinstance(entry["first"], str)
        assert entry["active"] is True

    first_joints = next(f["first"] for f in state["faults"] if f["device"] == "joints")

    # Cannot resume while live faults remain
    after_denied_resume = wd.resume()
    assert after_denied_resume["held"] is True
    assert after_denied_resume["resumable"] is False

    # Recover inputs -> faults remain latched until resume(), with original "first" preserved
    live_recovered = wd.check_health(10.40, q_ok, [10.39, 10.39, 10.39], 10.39)
    assert live_recovered == {}
    latched = wd.fault_state()
    assert latched["held"] is True
    assert latched["resumable"] is True
    assert all(f["active"] is False for f in latched["faults"])
    assert next(f["first"] for f in latched["faults"] if f["device"] == "joints") == first_joints

    # Now resume clears latched faults
    cleared = wd.resume()
    assert cleared["held"] is False
    assert cleared["resumable"] is False
    assert cleared["faults"] == []


def test_real_guardrail_profiles_preserve_phase2_defaults() -> None:
    p2 = GuardrailConfig()
    assert np.isclose(p2.z_margin, 0.018, atol=1e-12)
    assert np.isclose(p2.workspace_x_max, 0.85, atol=1e-12)
    assert np.isclose(p2.workspace_y_abs, 0.65, atol=1e-12)
    assert np.isclose(p2.workspace_z_max, 1.45, atol=1e-12)
    assert np.isclose(p2.max_tcp_step_m, 0.05, atol=1e-12)
    assert np.isclose(p2.max_joint_step_rad, 0.25, atol=1e-12)
    assert np.isclose(p2.heartbeat_timeout_s, 0.15, atol=1e-12)
    assert np.isclose(p2.overspeed_rad_s, 3.0, atol=1e-12)
    assert np.isclose(p2.overspeed_duration_s, 0.02, atol=1e-12)
    assert np.isclose(p2.tracking_error_rad, 0.35, atol=1e-12)
    assert np.isclose(p2.tracking_error_duration_s, 0.05, atol=1e-12)
    assert np.isclose(p2.wbc_leg_drift_rad, 0.03, atol=1e-12)
    assert np.isclose(p2.wbc_head_drift_rad, 0.03, atol=1e-12)

    dry = GuardrailConfig.for_real_dry_run(z_table_g1=0.70)
    assert np.isclose(dry.z_table_g1, 0.70, atol=1e-12)
    assert np.isclose(dry.z_margin, 0.050, atol=1e-12)
    assert np.isclose(dry.max_tcp_step_m, 0.015, atol=1e-12)
    assert np.isclose(dry.max_joint_step_rad, 0.05, atol=1e-12)
    assert np.isclose(dry.workspace_x_max, 0.78, atol=1e-12)
    assert np.isclose(dry.workspace_y_abs, 0.58, atol=1e-12)
    assert np.isclose(dry.workspace_z_max, 1.35, atol=1e-12)

    table = GuardrailConfig.for_real_tabletop(z_table_g1=0.74)
    assert np.isclose(table.z_table_g1, 0.74, atol=1e-12)
    assert np.isclose(table.z_margin, 0.040, atol=1e-12)
    assert np.isclose(table.max_tcp_step_m, 0.050, atol=1e-12)
    assert np.isclose(table.max_joint_step_rad, 0.15, atol=1e-12)
    assert np.isclose(table.fault_trip_multiplier, 5.0, atol=1e-12)
    assert np.isclose(table.tracking_error_rad, 0.85, atol=1e-12)
    assert np.isclose(table.tracking_error_duration_s, 0.35, atol=1e-12)


def test_check_real_safety_heartbeat_and_duration_gates() -> None:
    cfg = GuardrailConfig.for_real_dry_run()
    wd = WatchdogMonitor(cfg)
    q = np.zeros(16, dtype=np.float64)

    # Healthy initial tick
    live = wd.check_real_safety(1.00, q, [1.00, 1.00, 1.00], 1.00, q_cmd=q, last_heartbeat_s=1.00)
    assert live == {}
    assert wd.fault_version == 0

    # Heartbeat timeout (> 0.50s for real profiles) latches atomically with single version bump
    live = wd.check_real_safety(1.02, q, [1.02, 1.02, 1.02], 1.02, q_cmd=q, last_heartbeat_s=0.40)
    assert "heartbeat" in live
    assert wd.held is True
    assert wd.fault_version == 1

    # Recover heartbeat and resume
    assert wd.check_real_safety(1.03, q, [1.03, 1.03, 1.03], 1.03, q_cmd=q, last_heartbeat_s=1.03) == {}
    assert wd.resume()["held"] is False

    # Overspeed duration gate (overspeed_rad_s=3.0, overspeed_duration_s=0.02)
    # Prime baseline after resume() reset internal velocity state
    assert wd.check_real_safety(1.035, q, [1.035, 1.035, 1.035], 1.035, last_heartbeat_s=1.035) == {}

    q_spike = q.copy()
    q_spike[0] = 0.05  # 0.05 / 0.01 = 5.0 rad/s > 3.0 rad/s
    live = wd.check_real_safety(1.045, q_spike, [1.045, 1.045, 1.045], 1.045, last_heartbeat_s=1.045)
    assert "overspeed" not in live  # single sample rejected by duration gate

    q_spike2 = q_spike.copy()
    q_spike2[0] = 0.10  # 5.0 rad/s, elapsed = 0.01s < 0.02s
    live = wd.check_real_safety(1.055, q_spike2, [1.055, 1.055, 1.055], 1.055, last_heartbeat_s=1.055)
    assert "overspeed" not in live

    q_spike3 = q_spike2.copy()
    q_spike3[0] = 0.15  # 5.0 rad/s, elapsed = 0.02s >= 0.02s -> trips
    live = wd.check_real_safety(1.065, q_spike3, [1.065, 1.065, 1.065], 1.065, last_heartbeat_s=1.065)
    assert "overspeed" in live

    # Stop moving -> recovers live, resume resets internal duration timers
    assert wd.check_real_safety(1.07, q_spike3, [1.07, 1.07, 1.07], 1.07, last_heartbeat_s=1.07) == {}
    assert wd.resume()["held"] is False

    # Tracking error duration gate (tracking_error_rad=0.35, tracking_error_duration_s=0.05)
    q_cmd = q_spike3.copy()
    q_cmd[1] = 0.50  # error 0.50 > 0.35
    for t in (1.08, 1.10, 1.12):
        live = wd.check_real_safety(t, q_spike3, [t, t, t], t, q_cmd=q_cmd, last_heartbeat_s=t)
        assert "tracking_error" not in live
    live = wd.check_real_safety(1.13, q_spike3, [1.13, 1.13, 1.13], 1.13, q_cmd=q_cmd, last_heartbeat_s=1.13)
    assert "tracking_error" in live

    # Converge command and resume, then verify timer reset (single overspeed sample after resume must NOT trip)
    assert wd.check_real_safety(1.14, q_spike3, [1.14, 1.14, 1.14], 1.14, q_cmd=q_spike3, last_heartbeat_s=1.14) == {}
    assert wd.resume()["held"] is False

    # Prime baseline sample after resume, then send a single 0.05s-late fast sample:
    assert wd.check_real_safety(1.15, q_spike3, [1.15, 1.15, 1.15], 1.15, last_heartbeat_s=1.15) == {}
    q_after = q_spike3.copy()
    q_after[0] += 0.25  # 5.0 rad/s over 0.05s, still only 1 sample
    live = wd.check_real_safety(1.20, q_after, [1.20, 1.20, 1.20], 1.20, last_heartbeat_s=1.20)
    assert "overspeed" not in live


def test_check_real_safety_track1_wbc_torso_head_drift() -> None:
    cfg = GuardrailConfig.for_real_dry_run()
    wd = WatchdogMonitor(cfg)
    q = np.zeros(16, dtype=np.float64)
    leg_ref = np.array([0.65, 1.60, 0.95, 0.0, 0.0])
    head_ref = np.array([0.0, 0.45])
    leg_drifted = leg_ref + np.array([0.035, 0.0, 0.0, 0.0, 0.0])
    head_drifted = head_ref + np.array([0.0, 0.035])

    # Track 2 ignores WBC leg/head drift
    live_t2 = wd.check_real_safety(
        2.00,
        q,
        [2.00, 2.00, 2.00],
        2.00,
        leg_q=leg_drifted,
        leg_q_ref=leg_ref,
        head_q=head_drifted,
        head_q_ref=head_ref,
        last_heartbeat_s=2.00,
        track="track2",
    )
    assert live_t2 == {}

    # Track 1 trips on leg drift > 0.03 rad
    live_leg = wd.check_real_safety(
        2.02,
        q,
        [2.02, 2.02, 2.02],
        2.02,
        leg_q=leg_drifted,
        leg_q_ref=leg_ref,
        head_q=head_ref,
        head_q_ref=head_ref,
        last_heartbeat_s=2.02,
        track="track1",
    )
    assert "wbc_torso_head_drift" in live_leg
    assert "leg_drift" in live_leg["wbc_torso_head_drift"]

    # Recover leg, trip head drift > 0.03 rad
    assert (
        wd.check_real_safety(
            2.04,
            q,
            [2.04, 2.04, 2.04],
            2.04,
            leg_q=leg_ref,
            leg_q_ref=leg_ref,
            head_q=head_ref,
            head_q_ref=head_ref,
            last_heartbeat_s=2.04,
            track="track1",
        )
        == {}
    )
    assert wd.resume()["held"] is False

    live_head = wd.check_real_safety(
        2.06,
        q,
        [2.06, 2.06, 2.06],
        2.06,
        leg_q=leg_ref,
        leg_q_ref=leg_ref,
        head_q=head_drifted,
        head_q_ref=head_ref,
        last_heartbeat_s=2.06,
        track="track1",
    )
    assert "wbc_torso_head_drift" in live_head
    assert "head_drift" in live_head["wbc_torso_head_drift"]
