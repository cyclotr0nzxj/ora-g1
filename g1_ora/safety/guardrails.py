"""Safety guardrails (G1-G3, G5) and watchdog fault-latch monitor for Galbot G1."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

_ARM_JOINT_INDICES: np.ndarray = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14], dtype=np.int32)
_GRIPPER_INDICES: np.ndarray = np.array([7, 15], dtype=np.int32)
_CONTROL_DT_30HZ: float = 1.0 / 30.0


@dataclass
class GuardrailConfig:
    """Thresholds for Z-floor, torso BBox, workspace fence, step clamps, and watchdog."""

    z_table_g1: float = 0.72
    z_margin: float = 0.018
    torso_x_max: float = 0.25
    torso_y_abs: float = 0.24
    workspace_x_min: float = 0.22
    workspace_x_max: float = 0.85
    workspace_y_abs: float = 0.65
    workspace_z_max: float = 1.45
    min_inter_arm_dist: float = 0.08
    max_tcp_step_m: float = 0.05
    max_joint_step_rad: float = 0.25
    fault_trip_multiplier: float = 3.0
    stale_frame_s: float = 0.25
    first_frame_s: float = 1.0
    stale_feedback_s: float = 0.10
    strict_z_floor: bool = False
    elbow_z_margin: float = 0.03
    heartbeat_timeout_s: float = 0.15
    overspeed_rad_s: float = 3.0
    overspeed_duration_s: float = 0.02
    tracking_error_rad: float = 0.35
    tracking_error_duration_s: float = 0.05
    wbc_leg_drift_rad: float = 0.03
    wbc_head_drift_rad: float = 0.03
    track1_finger_clearance_m: float = 0.010

    @classmethod
    def for_real_dry_run(cls, z_table_g1: float = 0.72) -> GuardrailConfig:
        """Conservative guardrail profile for real-robot dry runs."""
        return cls(
            z_table_g1=float(z_table_g1),
            z_margin=0.050,
            max_tcp_step_m=0.015,
            max_joint_step_rad=0.05,
            workspace_x_max=0.78,
            workspace_y_abs=0.58,
            workspace_z_max=1.35,
            stale_feedback_s=0.50,
            stale_frame_s=0.75,
            heartbeat_timeout_s=0.50,
        )

    @classmethod
    def for_real_tabletop(cls, z_table_g1: float = 0.72) -> GuardrailConfig:
        """Guardrail profile for supervised real-robot tabletop manipulation."""
        return cls(
            z_table_g1=float(z_table_g1),
            z_margin=0.040,
            max_tcp_step_m=0.050,
            max_joint_step_rad=0.15,
            fault_trip_multiplier=5.0,
            tracking_error_rad=0.85,
            tracking_error_duration_s=0.35,
            stale_feedback_s=0.50,
            stale_frame_s=0.75,
            heartbeat_timeout_s=0.50,
        )

    @property
    def z_floor(self) -> float:
        return float(self.z_table_g1 + self.z_margin)

    @property
    def elbow_z_floor(self) -> float:
        return float(self.z_table_g1 + self.elbow_z_margin)


@dataclass
class GuardrailOutcome:
    """Result of Cartesian TCP target guardrail evaluation."""

    accepted: bool
    p_left: np.ndarray
    p_right: np.ndarray
    warnings: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    fault_tripped: bool = False


class SafetyGuardrails:
    """Enforces G1 (Z-floor), G2 (torso BBox & workspace fence), and G3 (step clamp)."""

    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self.config = GuardrailConfig() if config is None else config

    def check_tcp_targets(
        self,
        p_left: npt.ArrayLike,
        p_right: npt.ArrayLike,
        p_left_prev: npt.ArrayLike | None = None,
        p_right_prev: npt.ArrayLike | None = None,
    ) -> GuardrailOutcome:
        cfg = self.config
        p_l = np.asarray(p_left, dtype=np.float64).copy()
        p_r = np.asarray(p_right, dtype=np.float64).copy()
        if p_l.shape != (3,) or p_r.shape != (3,) or not (np.all(np.isfinite(p_l)) and np.all(np.isfinite(p_r))):
            return GuardrailOutcome(
                accepted=False,
                p_left=np.zeros(3, dtype=np.float64),
                p_right=np.zeros(3, dtype=np.float64),
                warnings=["nonfinite_tcp_target"],
                reasons=["nonfinite_tcp_target"],
                fault_tripped=True,
            )

        warnings: list[str] = []
        reasons: list[str] = []
        accepted = True
        fault_tripped = False
        z_floor = cfg.z_floor

        # G1 Z-Floor
        for side, p in (("left", p_l), ("right", p_r)):
            if p[2] < z_floor:
                if "z_floor_clamp" not in warnings:
                    warnings.append("z_floor_clamp")
                if cfg.strict_z_floor:
                    accepted = False
                    reasons.append(f"{side}:z_floor_violation")
                else:
                    p[2] = z_floor

        # G2 Torso BBox & Workspace Fence
        for side, p in (("left", p_l), ("right", p_r)):
            if p[0] < cfg.torso_x_max and abs(p[1]) < cfg.torso_y_abs:
                accepted = False
                fault_tripped = True
                reason = f"{side}:torso_bbox"
                reasons.append(reason)
                warnings.append(reason)
            if (
                p[0] < cfg.workspace_x_min
                or p[0] > cfg.workspace_x_max
                or abs(p[1]) > cfg.workspace_y_abs
                or p[2] < z_floor - 1e-12
                or p[2] > cfg.workspace_z_max
            ):
                accepted = False
                fault_tripped = True
                reason = f"{side}:workspace_fence"
                reasons.append(reason)
                warnings.append(reason)

        # Inter-arm minimum distance
        inter_dist = float(np.linalg.norm(p_l - p_r))
        if inter_dist < cfg.min_inter_arm_dist:
            accepted = False
            fault_tripped = True
            reasons.append("inter_arm_collision")
            warnings.append("inter_arm_collision")

        # G3 Cartesian Step
        checked: list[np.ndarray] = []
        for side, p, p_prev_in in (("left", p_l, p_left_prev), ("right", p_r, p_right_prev)):
            if p_prev_in is None:
                checked.append(p)
                continue
            p_prev = np.asarray(p_prev_in, dtype=np.float64)
            if p_prev.shape != (3,) or not np.all(np.isfinite(p_prev)):
                accepted = False
                fault_tripped = True
                reasons.append(f"{side}:nonfinite_prev")
                warnings.append(f"{side}:nonfinite_prev")
                checked.append(p)
                continue
            delta = p - p_prev
            step = float(np.linalg.norm(delta))
            if step > cfg.fault_trip_multiplier * cfg.max_tcp_step_m:
                accepted = False
                fault_tripped = True
                reason = f"{side}:tcp_step_fault"
                reasons.append(reason)
                warnings.append(reason)
                checked.append(p_prev.copy())
            elif step > cfg.max_tcp_step_m:
                p = p_prev + delta * (cfg.max_tcp_step_m / step)
                if not cfg.strict_z_floor and p[2] < z_floor:
                    p[2] = z_floor
                warnings.append(f"{side}:tcp_step_clamp")
                checked.append(p)
            else:
                checked.append(p)

        return GuardrailOutcome(
            accepted=accepted,
            p_left=checked[0],
            p_right=checked[1],
            warnings=warnings,
            reasons=reasons,
            fault_tripped=fault_tripped,
        )

    def check_joint_path(self, kin, start, end, *, policy: bool = True) -> str | None:
        """Sample the interpolated joint path and finger opening range before dispatch."""
        a, b = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
        if a.shape != (16,) or b.shape != (16,) or not np.isfinite([a, b]).all():
            return "nonfinite joint path"
        cfg = self.config
        count = max(1, int(np.ceil(np.max(np.abs((b-a)[_ARM_JOINT_INDICES])) / .025)))
        grip_count = max(1, int(np.ceil(np.max(np.abs((b-a)[_GRIPPER_INDICES])) / .10)))
        for t in np.linspace(0., 1., count+1):
            q = a + t*(b-a)
            (left, _), (right, _) = kin.tcp_poses(q)
            if policy:
                # The FK result must satisfy the original fence without any Cartesian clipping.
                outcome = self.check_tcp_targets(left, right)
                if not outcome.accepted or outcome.warnings:
                    return f"FK workspace/height: {outcome.reasons or outcome.warnings}"
            if min(p[2] for p in kin.elbow_positions(q)) < cfg.z_table_g1 + .01:
                return "FK elbow clearance"
            # Gripper RPCs are independent of arm playback, so check every sampled opening
            # across the commanded range at each sampled arm pose.
            for grip_t in np.linspace(0., 1., grip_count+1):
                q[_GRIPPER_INDICES] = a[_GRIPPER_INDICES] + grip_t*(b-a)[_GRIPPER_INDICES]
                tip = min(kin.finger_min_z(q))
                if tip < cfg.z_table_g1 + .005:
                    return f"FK finger clearance: {tip:.4f} m < {cfg.z_table_g1 + .005:.4f} m"
        return None

    def check_ik_knots(self, kin, seed, knots, goals) -> str | None:
        previous = seed
        for index, (row, goal) in enumerate(zip(knots, goals)):
            for (p, r), (target, rotation, _) in zip(kin.tcp_poses(row), goal):
                distance = np.linalg.norm(p-target)
                angle = np.arccos(np.clip((np.trace(r.T @ rotation)-1)/2, -1., 1.))
                if distance >= .002 or angle > np.deg2rad(12):
                    return f"IK residual row {index}: {distance*1000:.1f} mm, {np.rad2deg(angle):.1f} deg"
            issue = self.check_joint_path(kin, previous, row)
            if issue:
                return f"row {index}: {issue}"
            previous = row
        return None

    def filter_joint_command(
        self,
        q_prev16: npt.ArrayLike,
        q_cmd16: npt.ArrayLike,
        bounds16: npt.ArrayLike,
        *,
        dt: float = _CONTROL_DT_30HZ,
    ) -> tuple[np.ndarray, list[str], bool]:
        """Rate-limit and bounds-clip 16D joint command scaled by ``dt``."""
        dt_f = float(dt)
        if not np.isfinite(dt_f) or dt_f <= 0.0:
            raise ValueError(f"dt must be finite and positive, got {dt}")

        bounds = np.asarray(bounds16, dtype=np.float64)
        if bounds.shape != (16, 2) or np.any(np.isnan(bounds)) or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError(f"bounds16 must have ordered shape (16, 2), got {bounds.shape}")

        q_prev = np.asarray(q_prev16, dtype=np.float64)
        q_cmd = np.asarray(q_cmd16, dtype=np.float64)
        if q_prev.shape != (16,) or not np.all(np.isfinite(q_prev)):
            safe_fallback = np.clip(np.zeros(16, dtype=np.float64), bounds[:, 0], bounds[:, 1])
            return safe_fallback, ["nonfinite_prev_joint"], True
        if q_cmd.shape != (16,) or not np.all(np.isfinite(q_cmd)):
            return np.clip(q_prev, bounds[:, 0], bounds[:, 1]), ["nonfinite_joint_command"], True

        cfg = self.config
        step_limit = cfg.max_joint_step_rad * (dt_f / _CONTROL_DT_30HZ)
        delta_arm = q_cmd[_ARM_JOINT_INDICES] - q_prev[_ARM_JOINT_INDICES]
        max_delta = float(np.max(np.abs(delta_arm)))

        warnings: list[str] = []
        if max_delta > cfg.fault_trip_multiplier * step_limit:
            warnings.append(f"joint_step_fault:{max_delta:.4f}>{cfg.fault_trip_multiplier * step_limit:.4f}")
            return np.clip(q_prev, bounds[:, 0], bounds[:, 1]), warnings, True

        safe_q = q_cmd.copy()
        if max_delta > step_limit:
            warnings.append("joint_step_clamp")
            safe_q[_ARM_JOINT_INDICES] = q_prev[_ARM_JOINT_INDICES] + np.clip(delta_arm, -step_limit, step_limit)

        safe_q[_GRIPPER_INDICES] = np.clip(safe_q[_GRIPPER_INDICES], 0.0, 1.0)
        safe_q = np.clip(safe_q, bounds[:, 0], bounds[:, 1])
        return safe_q, warnings, False

    def check_elbow_clearance(
        self,
        p_elbow_left: npt.ArrayLike,
        p_elbow_right: npt.ArrayLike,
    ) -> tuple[bool, list[str]]:
        """Check whether both elbow positions are finite and above ``elbow_z_floor``."""
        z_floor = self.config.elbow_z_floor
        warnings: list[str] = []
        ok = True
        for side, p_in in (("left", p_elbow_left), ("right", p_elbow_right)):
            p = np.asarray(p_in, dtype=np.float64)
            if p.shape != (3,) or not np.all(np.isfinite(p)):
                ok = False
                warnings.append(f"{side}:nonfinite_elbow")
            elif float(p[2]) < z_floor:
                ok = False
                warnings.append(f"{side}:elbow_z_clearance({float(p[2]):.3f}<{z_floor:.3f})")
        return ok, warnings


class WatchdogMonitor:
    """Implements G5 Watchdog & Fault Latch compatible with StationServer fault schema."""

    def __init__(self, config: GuardrailConfig | None = None) -> None:
        self._lock = threading.RLock()
        self.config = GuardrailConfig() if config is None else config
        self.faults: dict[str, str] = {}
        self.first_faults: dict[str, str] = {}
        self.live: dict[str, str] = {}
        self._fault_version: int = 0
        self._start_s: float | None = None
        self._prev_arm_q: np.ndarray | None = None
        self._prev_arm_t_s: float | None = None
        self._overspeed_since_s: float | None = None
        self._tracking_err_since_s: float | None = None

    @property
    def fault_version(self) -> int:
        with self._lock:
            return self._fault_version

    @fault_version.setter
    def fault_version(self, value: int) -> None:
        with self._lock:
            self._fault_version = int(value)

    @property
    def held(self) -> bool:
        with self._lock:
            return bool(self.faults)

    def update_live(self, live_faults: dict[str, str]) -> bool:
        """Update currently active faults, latching any new faults and incrementing version on change."""
        incoming = {str(k): str(v) for k, v in live_faults.items()}
        with self._lock:
            old_faults = dict(self.faults)
            old_live = dict(self.live)
            self.live = incoming

            for dev, detail in incoming.items():
                if dev not in self.first_faults:
                    self.first_faults[dev] = detail
                self.faults[dev] = detail

            changed = (old_faults != self.faults) or (old_live != self.live)
            if changed:
                self._fault_version += 1
            return changed

    def latch_fault(self, device: str, detail: str, *, active: bool = False) -> None:
        """Latch a fault directly (optionally leaving ``active=False`` for transient trips)."""
        dev = str(device)
        det = str(detail)
        with self._lock:
            changed = dev not in self.faults or self.faults[dev] != det
            if dev not in self.first_faults:
                self.first_faults[dev] = det
            self.faults[dev] = det
            if active:
                if self.live.get(dev) != det:
                    changed = True
                self.live[dev] = det
            if changed:
                self._fault_version += 1

    def _extract_arm_joints(self, q: npt.ArrayLike) -> np.ndarray | None:
        arr = np.asarray(q, dtype=np.float64)
        if arr.shape == (16,):
            return arr[_ARM_JOINT_INDICES]
        if arr.shape == (14,):
            return arr
        return None

    def _reset_duration_timers_locked(self) -> None:
        self._prev_arm_q = None
        self._prev_arm_t_s = None
        self._overspeed_since_s = None
        self._tracking_err_since_s = None

    def _evaluate_health_locked(
        self,
        now: float,
        q_meas: npt.ArrayLike | None,
        frame_times_s: Sequence[float | None],
        feedback_time_s: float | None,
    ) -> dict[str, str]:
        if self._start_s is None:
            self._start_s = now
        start_s = self._start_s
        cfg = self.config
        live: dict[str, str] = {}

        if q_meas is None:
            live["joints"] = "missing joint feedback"
        else:
            q_arr = np.asarray(q_meas, dtype=np.float64)
            if not np.all(np.isfinite(q_arr)):
                live["joints"] = "non-finite joint feedback"

        if feedback_time_s is None:
            if (now - start_s) > cfg.stale_feedback_s:
                live["feedback"] = f"missing joint feedback ({now - start_s:.3f}s)"
        else:
            age = now - float(feedback_time_s)
            if age > cfg.stale_feedback_s:
                live["feedback"] = f"joint feedback stale ({age:.3f}s > {cfg.stale_feedback_s:.3f}s)"

        for idx, ft in enumerate(frame_times_s):
            if ft is None:
                elapsed = now - start_s
                if elapsed > cfg.first_frame_s:
                    live[f"camera_{idx}"] = f"no frame within {cfg.first_frame_s:.2f}s"
            else:
                age = now - float(ft)
                if age > cfg.stale_frame_s:
                    live[f"camera_{idx}"] = f"camera frame stale ({age:.3f}s > {cfg.stale_frame_s:.3f}s)"

        return live

    def check_health(
        self,
        now_s: float,
        q_meas: npt.ArrayLike | None,
        frame_times_s: Sequence[float | None],
        feedback_time_s: float | None,
    ) -> dict[str, str]:
        """Evaluate joint feedback, NaN/Inf, and camera frame freshness."""
        now = float(now_s)
        with self._lock:
            live = self._evaluate_health_locked(now, q_meas, frame_times_s, feedback_time_s)
            self.update_live(live)
            return dict(self.live)

    def check_real_safety(
        self,
        now_s: float,
        q_meas: npt.ArrayLike | None,
        frame_times_s: Sequence[float | None],
        feedback_time_s: float | None,
        *,
        q_cmd: npt.ArrayLike | None = None,
        leg_q: npt.ArrayLike | None = None,
        leg_q_ref: npt.ArrayLike | None = None,
        head_q: npt.ArrayLike | None = None,
        head_q_ref: npt.ArrayLike | None = None,
        last_heartbeat_s: float | None = None,
        track: str = "track2",
    ) -> dict[str, str]:
        """Evaluate base health checks plus heartbeat, overspeed, tracking error, and WBC drift."""
        now = float(now_s)
        with self._lock:
            cfg = self.config
            live = self._evaluate_health_locked(now, q_meas, frame_times_s, feedback_time_s)

            # Heartbeat timeout
            if last_heartbeat_s is not None:
                hb_age = now - float(last_heartbeat_s)
                if not np.isfinite(hb_age) or hb_age > cfg.heartbeat_timeout_s:
                    live["heartbeat"] = f"heartbeat timeout ({hb_age:.3f}s > {cfg.heartbeat_timeout_s:.3f}s)"

            # Sustained arm overspeed and tracking error
            joints_ok = "joints" not in live and q_meas is not None
            arm_meas = self._extract_arm_joints(q_meas) if joints_ok else None
            if arm_meas is not None and np.all(np.isfinite(arm_meas)):
                if self._prev_arm_q is not None and self._prev_arm_t_s is not None:
                    dt = now - self._prev_arm_t_s
                    if dt > 1e-6 and self._prev_arm_q.shape == arm_meas.shape:
                        max_speed = float(np.max(np.abs(arm_meas - self._prev_arm_q)) / dt)
                        if max_speed > cfg.overspeed_rad_s:
                            if self._overspeed_since_s is None:
                                self._overspeed_since_s = now
                            elapsed_os = now - self._overspeed_since_s
                            if elapsed_os >= cfg.overspeed_duration_s - 1e-12:
                                live["overspeed"] = (
                                    f"arm overspeed ({max_speed:.3f} > {cfg.overspeed_rad_s:.3f} rad/s "
                                    f"for {elapsed_os:.3f}s)"
                                )
                        else:
                            self._overspeed_since_s = None
                        self._prev_arm_q = arm_meas.copy()
                        self._prev_arm_t_s = now
                    elif self._prev_arm_q.shape != arm_meas.shape:
                        self._overspeed_since_s = None
                        self._prev_arm_q = arm_meas.copy()
                        self._prev_arm_t_s = now
                else:
                    self._prev_arm_q = arm_meas.copy()
                    self._prev_arm_t_s = now

                if q_cmd is None:
                    self._tracking_err_since_s = None
                else:
                    arm_cmd = self._extract_arm_joints(q_cmd)
                    if arm_cmd is None or arm_cmd.shape != arm_meas.shape or not np.all(np.isfinite(arm_cmd)):
                        self._tracking_err_since_s = None
                        live["tracking_error"] = "invalid joint command"
                    else:
                        err = np.abs(arm_cmd - arm_meas)
                        worst_idx = int(_ARM_JOINT_INDICES[int(np.argmax(err))])
                        max_err = float(np.max(err))
                        if max_err > cfg.tracking_error_rad:
                            if self._tracking_err_since_s is None:
                                self._tracking_err_since_s = now
                            elapsed_te = now - self._tracking_err_since_s
                            if elapsed_te >= cfg.tracking_error_duration_s - 1e-12:
                                live["tracking_error"] = (
                                    f"tracking error ({max_err:.3f} > {cfg.tracking_error_rad:.3f} rad "
                                    f"at q16[{worst_idx}] for {elapsed_te:.3f}s)"
                                )
                        else:
                            self._tracking_err_since_s = None
            else:
                self._reset_duration_timers_locked()

            # Track 1 WBC leg/head drift
            if track == "track1":
                drift_msgs: list[str] = []
                if leg_q is not None and leg_q_ref is not None:
                    lq = np.asarray(leg_q, dtype=np.float64)
                    lq_ref = np.asarray(leg_q_ref, dtype=np.float64)
                    if lq.shape != lq_ref.shape or not (np.all(np.isfinite(lq)) and np.all(np.isfinite(lq_ref))):
                        drift_msgs.append("invalid leg feedback/ref")
                    else:
                        leg_drift = float(np.max(np.abs(lq - lq_ref)))
                        if leg_drift > cfg.wbc_leg_drift_rad:
                            drift_msgs.append(f"leg_drift={leg_drift:.4f}>{cfg.wbc_leg_drift_rad:.4f}rad")
                if head_q is not None and head_q_ref is not None:
                    hq = np.asarray(head_q, dtype=np.float64)
                    hq_ref = np.asarray(head_q_ref, dtype=np.float64)
                    if hq.shape != hq_ref.shape or not (np.all(np.isfinite(hq)) and np.all(np.isfinite(hq_ref))):
                        drift_msgs.append("invalid head feedback/ref")
                    else:
                        head_drift = float(np.max(np.abs(hq - hq_ref)))
                        if head_drift > cfg.wbc_head_drift_rad:
                            drift_msgs.append(f"head_drift={head_drift:.4f}>{cfg.wbc_head_drift_rad:.4f}rad")
                if drift_msgs:
                    live["wbc_torso_head_drift"] = "; ".join(drift_msgs)

            self.update_live(live)
            return dict(self.live)

    def resume(self) -> dict:
        """Clear latched faults ONLY if no live faults remain; return fault_state()."""
        with self._lock:
            if not self.live and self.faults:
                self.faults.clear()
                self.first_faults.clear()
                self._reset_duration_timers_locked()
                self._fault_version += 1
            return self.fault_state()

    def fault_state(self) -> dict:
        """Return StationServer-compatible fault status payload."""
        with self._lock:
            faults = [
                {
                    "device": d,
                    "detail": self.live.get(d, self.faults[d]),
                    "first": self.first_faults[d],
                    "active": d in self.live,
                }
                for d in self.faults
            ]
            return {
                "faults": faults,
                "held": bool(self.faults),
                "resumable": bool(self.faults) and not bool(self.live),
                "arms": ["left", "right"],
                "home": "home pose",
                "version": self._fault_version,
            }
