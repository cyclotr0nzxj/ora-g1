"""Real Galbot G1 station adapter compatible with Ora StationServer.

Supports three modes over the Python 3.8 HPU TCP bridge:
- Mode A (``readonly=True``, Phase 3a default): Live rectified observations, FK/IK +
  Track 1 WBC ``xyzw`` dry-run diagnostics, 3D MuJoCo mirror, and ZERO write RPCs.
- Mode B (``readonly=False, track="track2"``): 30 Hz FOH-interpolated 7-DoF IK +
  ``cmd_joints`` (or ``cmd_joints_batch`` when ``batch=True``) + ``cmd_gripper``.
- Mode C (``readonly=False, track="track1"``): 30 Hz WBC ``set_end_effector_command``
  streaming in ``*_arm_end_effector_mount_link`` ``[x, y, z, qx, qy, qz, qw]``
  (``xyzw``) with shortest-arc SLERP interpolation and torso/head drift latch.
"""

from __future__ import annotations

import collections
import contextlib
import importlib.util
import math
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np
import numpy.typing as npt

if importlib.util.find_spec("ora") is None:
    _ORA_ROOT = Path(__file__).resolve().parents[2] / "Ora"
    if _ORA_ROOT.is_dir() and str(_ORA_ROOT) not in sys.path:
        sys.path.insert(0, str(_ORA_ROOT))

from ora.playground.presets import PRESETS  # noqa: E402

from g1_ora.adapters.galbot_g1_sim import Job  # noqa: E402
from g1_ora.config.loader import StationConfig, load_station_config  # noqa: E402
from g1_ora.hpu_bridge.bridge_server import (  # noqa: E402
    ARM14_BOUNDS,
    HEAD_BOUNDS,
    LEG_BOUNDS,
    MOVE_HOME_LEG_HEAD_SKIP_EPS_RAD,
    MOVE_HOME_LEG_HEAD_SPEED_HARD_CAP,
    RECOVERABLE_HOME_FAULTS,
)
from g1_ora.hpu_bridge.protocol import HpuBridgeClient  # noqa: E402
from g1_ora.kinematics.frame_align import (  # noqa: E402
    T_MOUNT_TO_GRASP_OFFSET,
    decode_action_chunk,
    encode_state20,
    grasp_pose_to_mount_pose,
    ora_grip_to_mujoco,
    ora_grip_to_sdk_width,
    sdk_width_to_ora_grip,
    stationary_arm_mask,
    stationary_arm_mask_variable,
    wbc_mount_poses,
    wbc_pose_error,
)
from g1_ora.kinematics.ik_7dof import (  # noqa: E402
    DEFAULT_G1_XML,
    FOHChunkPlayer,
    G1_ZERO_Q16,
    GRIPPER_JOINTS,
    HEAD_JOINTS,
    LEFT_ARM_JOINTS,
    LEG_JOINTS,
    RIGHT_ARM_JOINTS,
    T_TCP_TO_GRASP_OFFSET,
    G1ArmIK7DoF,
    QuinticRamp,
    q16_to_q14,
)
from g1_ora.safety.guardrails import (  # noqa: E402
    GuardrailConfig,
    SafetyGuardrails,
    WatchdogMonitor,
)
from g1_ora.safety.mesh_clearance import MeshClearance  # noqa: E402
from g1_ora.sim.scene import set_pose_and_sync_state  # noqa: E402
from g1_ora.sim.view import G1StationView  # noqa: E402
from g1_ora.sim.viser_view import G1ViserView  # noqa: E402
from g1_ora.vision.camera_align import G1CameraPipeline, HeadFisheyeCalib  # noqa: E402

CONTROL_DT = 1.0 / 30.0
MIN_PLAYBACK_SPEED = 0.10
IDLE_FROM_REST_S = 1.0
AT_HOME_EPS = 0.05
WBC_HOME_POSITION_M = 0.002
WBC_HOME_ANGLE_RAD = math.radians(1.0)
TRACK1_CHUNK_ENTRY_MAX_STEP_M = 0.080
TRACK1_CHUNK_ENTRY_MAX_ROT_RAD = math.radians(30.0)
TRACK1_INTRA_MAX_STEP_M = 0.025
TRACK1_INTRA_MAX_ROT_RAD = math.radians(15.0)
TRACK1_MAX_STEP_ROT_RAD = math.radians(5.0)
TRACK1_FINGER_SAMPLE_PAD_M = 0.0005  # additional allowance for the finite opening sweep
TRACK1_Z_TRACKING_MARGIN_M = 0.001  # command headroom only, never a feedback tolerance
# Turn 0 / mid-episode reasoning turns routinely take 6–15s while Pilot replays the
# same capture; actual robot motion while idle is independently guarded by
# wbc_pose_error against TRACK1_ANCHOR_DRIFT_POS_M / TRACK1_ANCHOR_DRIFT_ROT_RAD.
TRACK1_STALE_ANCHOR_S = 30.0
TRACK1_ANCHOR_DRIFT_POS_M = 0.030
TRACK1_ANCHOR_DRIFT_ROT_RAD = math.radians(10.0)
TRACK1_TRACKING_ERR_POS_M = 0.030
TRACK1_TRACKING_ERR_ROT_RAD = math.radians(15.0)
TRACK1_FEEDBACK_STALL_S = 0.35
HOME_RAMP_S = 3.0
CALIB_WARN_RAD = 0.02
GRIP_SEND_EPS_M = 5e-4
INIT_CONNECT_TIMEOUT_S = 5.0

TOP_SHAPE = (540, 960, 3)
WRIST_SHAPE = (360, 640, 3)

CAMERA_PROFILES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "yam_box": ((540, 960, 3), (360, 640, 3)),
    "yam": ((320, 512, 3), (200, 320, 3)),
}

TASKS: dict[str, str] = {
    "tabletop_pick_place": "pick up the red block and place it in the tray",
    "tabletop_sort_count": "put exactly two blocks into the tray and sort the remaining objects by color",
    "tabletop_clutter_pick": "pick up the requested item from the cluttered table and place it in the tray",
    "tabletop_bimanual_handover": "pick up the object on the left, hand it to the right hand, and place it on the right",
    "tabletop_stack_blocks": "stack the colored blocks into a neat tower on the center of the table",
}

_FOLLOWER_RATIOS: tuple[tuple[str, float], ...] = (
    ("r_inner_knuckle_joint", -1.0),
    ("r_finger_joint", 1.0),
    ("l_knuckle_joint", 1.0),
    ("l_inner_knuckle_joint", 1.0),
    ("l_finger_joint", -1.0),
)


def rotmat_to_quat_xyzw(mat: npt.ArrayLike) -> np.ndarray:
    """Convert proper SO(3) rotation matrix (3, 3) to unit quaternion [qx, qy, qz, qw] (xyzw)."""
    m = np.asarray(mat, dtype=np.float64)
    if m.shape != (3, 3) or not np.all(np.isfinite(m)):
        raise ValueError(f"Rotation matrix must be finite with shape (3, 3), got {m.shape}")

    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(0.0, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s

    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Degenerate rotation matrix produced zero-norm quaternion")
    q /= norm
    if q[3] < 0.0:
        q = -q
    return q


def quat_xyzw_to_rotmat(q_xyzw: npt.ArrayLike) -> np.ndarray:
    """Convert unit quaternion [qx, qy, qz, qw] (xyzw) to SO(3) rotation matrix (3, 3)."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError(f"Quaternion must be finite with shape (4,), got {q.shape}")
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError("Quaternion must have nonzero norm")
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def slerp_xyzw(q0: npt.ArrayLike, q1: npt.ArrayLike, t: float) -> np.ndarray:
    """Shortest-arc spherical linear interpolation between xyzw quaternions."""
    a = np.asarray(q0, dtype=np.float64).copy()
    b = np.asarray(q1, dtype=np.float64).copy()
    if a.shape != (4,) or b.shape != (4,) or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Quaternions must be finite with shape (4,)")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        raise ValueError("Quaternions must have nonzero norm")
    a /= na
    b /= nb

    u = float(np.clip(t, 0.0, 1.0))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))

    if dot > 0.9995:
        out = (1.0 - u) * a + u * b
    else:
        theta0 = math.acos(dot)
        sin_theta0 = math.sin(theta0)
        theta = theta0 * u
        out = (math.sin(theta0 - theta) / sin_theta0) * a + (math.sin(theta) / sin_theta0) * b
    out /= float(np.linalg.norm(out))
    return out


def _wbc_grasp_pose(mount: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of pose_to_mount_xyzw, with the tool offset in the rotating mount frame."""
    rotation = quat_xyzw_to_rotmat(mount[3:])
    return mount[:3] + rotation @ T_MOUNT_TO_GRASP_OFFSET, rotation


def pose_to_mount_xyzw(p_grasp: npt.ArrayLike, r_grasp: npt.ArrayLike) -> np.ndarray:
    """Convert grasp-pad pose to *_arm_end_effector_mount_link [x, y, z, qx, qy, qz, qw]."""
    p_mount, r_mount = grasp_pose_to_mount_pose(p_grasp, r_grasp)
    q_xyzw = rotmat_to_quat_xyzw(r_mount)
    return np.concatenate([p_mount, q_xyzw], axis=0)


def _quat_angle_xyzw(q0: np.ndarray, q1: np.ndarray) -> float:
    dot = float(np.clip(abs(float(np.dot(q0, q1))), 0.0, 1.0))
    return 2.0 * math.acos(dot)


def _interp_pose_xyzw(p0: np.ndarray, p1: np.ndarray, frac: float) -> np.ndarray:
    u = float(np.clip(frac, 0.0, 1.0))
    pos = (1.0 - u) * p0[:3] + u * p1[:3]
    quat = slerp_xyzw(p0[3:7], p1[3:7], u)
    return np.concatenate([pos, quat], axis=0)


def _align_quat_sign(q_prev: np.ndarray, q_cur: np.ndarray) -> np.ndarray:
    q = np.asarray(q_cur, dtype=np.float64).copy()
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("Quaternion must be finite with nonzero norm")
    q /= norm
    if float(np.dot(q_prev, q)) < 0.0:
        q = -q
    return q


def _track1_segment_steps(
    l0: np.ndarray,
    l1: np.ndarray,
    r0: np.ndarray,
    r1: np.ndarray,
    *,
    max_step_m: float,
    max_step_rot_rad: float = TRACK1_MAX_STEP_ROT_RAD,
    homing: bool = False,
) -> int:
    """Compute subdivisions so mount, grasp, and rotation stay within per-period limits."""
    dist_mount = max(
        float(np.linalg.norm(l1[:3] - l0[:3])),
        float(np.linalg.norm(r1[:3] - r0[:3])),
    )
    g_l0, _ = _wbc_grasp_pose(l0)
    g_l1, _ = _wbc_grasp_pose(l1)
    g_r0, _ = _wbc_grasp_pose(r0)
    g_r1, _ = _wbc_grasp_pose(r1)
    dist_grasp = max(
        float(np.linalg.norm(g_l1 - g_l0)),
        float(np.linalg.norm(g_r1 - g_r0)),
    )
    ang = max(
        _quat_angle_xyzw(l0[3:7], l1[3:7]),
        _quat_angle_xyzw(r0[3:7], r1[3:7]),
    )
    # Leave a small margin below max_step_m to avoid floating-point clamping at the HPU bridge.
    step_lim = max(float(max_step_m) - 1e-5, 1e-4)
    rot_lim = math.radians(1.0) if homing else max(float(max_step_rot_rad), 1e-3)
    steps = max(
        1,
        math.ceil(dist_mount / step_lim),
        math.ceil(dist_grasp / step_lim),
        math.ceil(ang / rot_lim),
    )
    if ang > 1e-3:
        for _ in range(4):
            max_chord = 0.0
            pm_l_prev, pm_r_prev = l0, r0
            pg_l_prev, pg_r_prev = g_l0, g_r0
            for k in range(1, steps + 1):
                u = k / steps
                pm_l = _interp_pose_xyzw(l0, l1, u)
                pm_r = _interp_pose_xyzw(r0, r1, u)
                pg_l, _ = _wbc_grasp_pose(pm_l)
                pg_r, _ = _wbc_grasp_pose(pm_r)
                max_chord = max(
                    max_chord,
                    float(np.linalg.norm(pm_l[:3] - pm_l_prev[:3])),
                    float(np.linalg.norm(pm_r[:3] - pm_r_prev[:3])),
                    float(np.linalg.norm(pg_l - pg_l_prev)),
                    float(np.linalg.norm(pg_r - pg_r_prev)),
                )
                pm_l_prev, pm_r_prev = pm_l, pm_r
                pg_l_prev, pg_r_prev = pg_l, pg_r
            if max_chord <= step_lim:
                break
            steps += 1
    return int(steps)


def _hpu_z_floor_for_track(
    hpu_safety: dict[str, Any] | None, track: str, fallback: float
) -> float:
    """Return the HPU Z-floor applicable to ``track``, preferring track-scoped keys."""
    if not isinstance(hpu_safety, dict):
        return float(fallback)
    key = "z_floor_track1" if track == "track1" else "z_floor_track2"
    val = hpu_safety.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    val = hpu_safety.get("z_floor")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return float(fallback)


class Track1GuardrailError(RuntimeError):
    """Keep the exact plan inputs for the episode recorder after a hold clears the anchor."""

    def __init__(self, message: str, diagnostics: dict[str, Any]):
        # The UI and journal also need to distinguish an unreachable endpoint
        # from a dipping rotation arc when the episode recorder is off.
        failure = diagnostics.get("failure", {})
        for i, side in enumerate(("left", "right")):
            if not any(f"{side}:{reason}" in failure.get("errors", ())
                       for reason in ("z_floor_violation", "finger_clearance")):
                continue
            floor = failure["z_floor_m"]
            sample = min(failure["mount_z_m"][i], failure["grasp_z_m"][i])
            gap = failure["finger_z_m"][i] - failure["table_z_m"]
            message += (f" | {side} {failure['phase']} floor={floor * 1000:.1f}mm"
                        f" sample_vs_floor={(sample - floor) * 1000:+.2f}mm")
            if "target_min_z_m" in failure:
                target = failure["target_min_z_m"][i]
                message += f" target_vs_floor={(target - floor) * 1000:+.2f}mm"
            message += f" finger_gap={gap * 1000:.2f}mm"
        super().__init__(message)
        self.plan_diagnostics = diagnostics


def _track1_z_limits(cfg: GuardrailConfig, hpu: dict[str, Any]) -> tuple[float, float, float]:
    """SDK Z coordinates for the table, the mount/grasp floor and the lowest finger."""
    hpu_table = hpu.get("z_table_sdk_m")
    if hpu_table is None:
        hpu_table = hpu.get("z_table_g1", cfg.z_table_g1)
    table = max(float(hpu_table), cfg.z_table_g1)
    floor = max(cfg.z_floor, _hpu_z_floor_for_track(hpu, "track1", cfg.z_floor))
    return table, floor, table + cfg.track1_finger_clearance_m + TRACK1_FINGER_SAMPLE_PAD_M


def _clamp_track1_z(mount: np.ndarray, fingers: np.ndarray, floor: float, finger_floor: float,
                    *, allow_floor_lift: bool = True) -> float:
    """Keep active commands above both hard floors by a small tracking margin."""
    grasp, rot = _wbc_grasp_pose(mount)
    lowest = float(grasp[2] + np.min(fingers @ rot[2]))
    clearance = min(min(mount[2], grasp[2]) - floor, lowest - finger_floor)
    if not allow_floor_lift and clearance < -1e-12:
        return 0.0  # leave an independent arc violation for the hard safety check
    dz = max(0.0, TRACK1_Z_TRACKING_MARGIN_M - clearance)
    if dz > 0.0:
        dz = float(dz) + 1e-12  # roundoff when converting back from mount to grasp
        mount[2] += dz
    return dz


def _check_track1_pose_safety(
    mount_l: np.ndarray,
    mount_r: np.ndarray,
    cfg: GuardrailConfig,
    hpu_safety: dict[str, Any] | None = None,
    *,
    finger_envelopes: tuple[np.ndarray, np.ndarray] | None = None,
    failure: dict[str, Any] | None = None,
) -> list[str]:
    """Validate Track 1 mount and grasp poses against Z-floor, torso BBox, workspace, and inter-arm rules."""
    reasons: list[str] = []
    for side, m in (("left", mount_l), ("right", mount_r)):
        if m.shape != (7,) or not np.all(np.isfinite(m)):
            return [f"{side}:nonfinite_pose"]
        if float(np.linalg.norm(m[3:7])) < 1e-6:
            return [f"{side}:zero_quat"]

    hpu = hpu_safety if isinstance(hpu_safety, dict) else {}
    table_z, z_floor, finger_floor = _track1_z_limits(cfg, hpu)
    torso_x_max = max(cfg.torso_x_max, float(hpu.get("torso_x_max", cfg.torso_x_max)))
    torso_y_abs = max(cfg.torso_y_abs, float(hpu.get("torso_y_abs", cfg.torso_y_abs)))
    ws_x_min = max(cfg.workspace_x_min, float(hpu.get("workspace_x_min", cfg.workspace_x_min)))
    ws_x_max = min(cfg.workspace_x_max, float(hpu.get("workspace_x_max", cfg.workspace_x_max)))
    ws_y_abs = min(cfg.workspace_y_abs, float(hpu.get("workspace_y_abs", cfg.workspace_y_abs)))
    ws_z_max = min(cfg.workspace_z_max, float(hpu.get("workspace_z_max", cfg.workspace_z_max)))
    min_iad = max(cfg.min_inter_arm_dist, float(hpu.get("min_inter_arm_dist", cfg.min_inter_arm_dist)))
    mount_slack = float(hpu.get("mount_workspace_x_slack_m", 0.18))

    p_m_l = mount_l[:3]
    p_m_r = mount_r[:3]
    p_g_l, r_l = _wbc_grasp_pose(mount_l)
    p_g_r, r_r = _wbc_grasp_pose(mount_r)
    if not all(map(math.isfinite, (table_z, z_floor, finger_floor))):
        return ["nonfinite_table_height"]
    finger_z = []

    for arm, (side, p_m, p_g, rot) in enumerate((("left", p_m_l, p_g_l, r_l), ("right", p_m_r, p_g_r, r_r))):
        if min(float(p_g[2]), float(p_m[2])) < z_floor - 1e-12:
            reasons.append(f"{side}:z_floor_violation")
        if finger_envelopes is not None:
            lowest = float(p_g[2] + np.min(finger_envelopes[arm] @ rot[2]))
            finger_z.append(lowest)
            if not math.isfinite(lowest) or lowest < finger_floor:
                reasons.append(f"{side}:finger_clearance")
        if (p_g[0] < torso_x_max and abs(p_g[1]) < torso_y_abs) or (
            p_m[0] < torso_x_max and abs(p_m[1]) < torso_y_abs
        ):
            reasons.append(f"{side}:torso_bbox")
        if (
            p_g[0] < ws_x_min
            or p_g[0] > ws_x_max
            or abs(p_g[1]) > ws_y_abs
            or p_g[2] > ws_z_max
        ):
            reasons.append(f"{side}:workspace_fence")
        if (
            p_m[0] < (ws_x_min - mount_slack)
            or p_m[0] > ws_x_max
            or abs(p_m[1]) > (ws_y_abs + mount_slack)
            or p_m[2] > (ws_z_max + 0.20)
        ):
            reasons.append(f"{side}:mount_workspace_fence")

    inter_dist = min(float(np.linalg.norm(p_g_l - p_g_r)), float(np.linalg.norm(p_m_l - p_m_r)))
    if inter_dist < min_iad:
        reasons.append("inter_arm_collision")
    if reasons and failure is not None:
        failure.update(table_z_m=table_z, z_floor_m=z_floor,
                       mount_z_m=[float(p_m_l[2]), float(p_m_r[2])],
                       grasp_z_m=[float(p_g_l[2]), float(p_g_r[2])], finger_z_m=finger_z)
    return reasons


@dataclass
class _QueuedWbcChunk:
    identity: float
    left_poses: np.ndarray   # (H, 7) xyzw
    right_poses: np.ndarray  # (H, 7) xyzw
    grips: np.ndarray        # (H, 2) ora [0=open, 1=closed]
    arms: tuple[bool, bool]  # stationary flags (left, right)


class _Track1PosePlayer:
    """30 Hz / speed Cartesian mount-pose interpolator with shortest-arc SLERP and arm locking."""

    def __init__(
        self,
        period: float,
        left_start_xyzw: np.ndarray,
        right_start_xyzw: np.ndarray,
        grips_start: np.ndarray,
        now: float,
        *,
        max_step_m: float = 0.015,
        max_step_rot_rad: float = TRACK1_MAX_STEP_ROT_RAD,
        homing: bool = False,
    ) -> None:
        self.period = float(period)
        self.max_step_m = max(float(max_step_m), 1e-4)
        self.max_step_rot_rad = max(float(max_step_rot_rad), 1e-3)
        self.homing = homing
        self._play_time: float | None = None
        self._left_pos = np.asarray(left_start_xyzw, dtype=np.float64).copy()
        self._right_pos = np.asarray(right_start_xyzw, dtype=np.float64).copy()
        self._grip_pos = np.asarray(grips_start, dtype=np.float64).copy()

        self._queue: collections.deque[_QueuedWbcChunk] = collections.deque()
        self._active: _QueuedWbcChunk | None = None
        self._ramping: bool = False
        self._row: int = 0
        self._seg_t: float = float(now)
        self._deadline: float | None = None
        self._seg_l0: np.ndarray | None = None
        self._seg_l1: np.ndarray | None = None
        self._seg_r0: np.ndarray | None = None
        self._seg_r1: np.ndarray | None = None
        self._seg_g0: np.ndarray | None = None
        self._seg_g1: np.ndarray | None = None
        self._locked_left: np.ndarray | None = None
        self._locked_right: np.ndarray | None = None
        self._started_once: bool = False
        self._last_identity: float = -math.inf
        self.events: list[tuple[float, int, int, float]] = []

    @property
    def active_identity(self) -> float | None:
        return None if self._active is None else self._active.identity

    @property
    def nq(self) -> int:
        return len(self._queue)

    @property
    def started_once(self) -> bool:
        return self._started_once

    def enqueue(
        self,
        identity: float,
        left_poses_xyzw: np.ndarray,
        right_poses_xyzw: np.ndarray,
        grips: np.ndarray,
        *,
        stationary_arms: tuple[bool, bool] = (False, False),
    ) -> None:
        ident = float(identity)
        if not np.isfinite(ident) or ident <= self._last_identity:
            raise ValueError(f"Track 1 chunk identities must increase ({ident} <= {self._last_identity})")
        lp = np.asarray(left_poses_xyzw, dtype=np.float64)
        rp = np.asarray(right_poses_xyzw, dtype=np.float64)
        gr = np.asarray(grips, dtype=np.float64)
        if lp.ndim != 2 or lp.shape[1] != 7 or rp.shape != lp.shape or gr.shape != (lp.shape[0], 2):
            raise ValueError(f"Invalid Track 1 chunk shapes: left={lp.shape}, right={rp.shape}, grips={gr.shape}")
        if lp.shape[0] < 1:
            raise ValueError("Track 1 chunk must contain at least 1 row")
        self._queue.append(
            _QueuedWbcChunk(
                identity=ident,
                left_poses=lp.copy(),
                right_poses=rp.copy(),
                grips=np.clip(gr.copy(), 0.0, 1.0),
                arms=(bool(stationary_arms[0]), bool(stationary_arms[1])),
            )
        )
        self._last_identity = ident

    def _start_chunk(self, now: float) -> None:
        chunk = self._queue.popleft()
        self._started_once = True
        self._locked_left = self._left_pos.copy() if chunk.arms[0] else None
        self._locked_right = self._right_pos.copy() if chunk.arms[1] else None
        if self._locked_left is not None:
            chunk.left_poses[:] = self._locked_left
        if self._locked_right is not None:
            chunk.right_poses[:] = self._locked_right

        q_prev_l = self._left_pos[3:7]
        q_prev_r = self._right_pos[3:7]
        for idx in range(chunk.left_poses.shape[0]):
            chunk.left_poses[idx, 3:7] = _align_quat_sign(q_prev_l, chunk.left_poses[idx, 3:7])
            chunk.right_poses[idx, 3:7] = _align_quat_sign(q_prev_r, chunk.right_poses[idx, 3:7])
            q_prev_l = chunk.left_poses[idx, 3:7]
            q_prev_r = chunk.right_poses[idx, 3:7]

        self._active = chunk
        self._row = 0
        self.events.append((chunk.identity, 0, int(chunk.left_poses.shape[0]), now))

        dist_mount = max(
            float(np.linalg.norm(chunk.left_poses[0, :3] - self._left_pos[:3])),
            float(np.linalg.norm(chunk.right_poses[0, :3] - self._right_pos[:3])),
        )
        g_l0, _ = _wbc_grasp_pose(self._left_pos)
        g_l1, _ = _wbc_grasp_pose(chunk.left_poses[0])
        g_r0, _ = _wbc_grasp_pose(self._right_pos)
        g_r1, _ = _wbc_grasp_pose(chunk.right_poses[0])
        dist_grasp = max(
            float(np.linalg.norm(g_l1 - g_l0)),
            float(np.linalg.norm(g_r1 - g_r0)),
        )
        ang = max(
            _quat_angle_xyzw(chunk.left_poses[0, 3:7], self._left_pos[3:7]),
            _quat_angle_xyzw(chunk.right_poses[0, 3:7], self._right_pos[3:7]),
        )
        if dist_mount > 1e-4 or dist_grasp > 1e-4 or ang > 1e-3 or self.homing:
            steps = _track1_segment_steps(
                self._left_pos,
                chunk.left_poses[0],
                self._right_pos,
                chunk.right_poses[0],
                max_step_m=self.max_step_m,
                max_step_rot_rad=self.max_step_rot_rad,
                homing=self.homing,
            )
            self._ramping = True
            self._seg_t = now
            self._deadline = now + steps * self.period
            self._seg_l0 = self._left_pos.copy()
            self._seg_r0 = self._right_pos.copy()
            self._seg_g0 = self._grip_pos.copy()
            self._seg_l1 = chunk.left_poses[0].copy()
            self._seg_r1 = chunk.right_poses[0].copy()
            self._seg_g1 = chunk.grips[0].copy()
        else:
            self._ramping = False
            self._setup_row_segment(now)

    def _setup_row_segment(self, t0: float) -> None:
        assert self._active is not None
        c = self._active
        self._seg_t = t0
        self._seg_l0 = c.left_poses[self._row].copy()
        self._seg_r0 = c.right_poses[self._row].copy()
        self._seg_g0 = c.grips[self._row].copy()
        if self._row + 1 < c.left_poses.shape[0]:
            self._seg_l1 = c.left_poses[self._row + 1].copy()
            self._seg_r1 = c.right_poses[self._row + 1].copy()
            self._seg_g1 = c.grips[self._row + 1].copy()
            steps = _track1_segment_steps(
                self._seg_l0,
                self._seg_l1,
                self._seg_r0,
                self._seg_r1,
                max_step_m=self.max_step_m,
                max_step_rot_rad=self.max_step_rot_rad,
                homing=self.homing,
            )
            self._deadline = t0 + steps * self.period
        else:
            self._deadline = t0 + self.period
            self._seg_l1 = self._seg_l0.copy()
            self._seg_r1 = self._seg_r0.copy()
            self._seg_g1 = self._seg_g0.copy()

    def sample(self, now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_now = float(now)
        if self._active is not None:
            # Cap per-tick clock advance for all Track 1 playback so loop stalls never skip steps.
            if self._play_time is not None:
                t_now = max(self._play_time, min(t_now, self._play_time + CONTROL_DT))
            self._play_time = t_now
        else:
            if not self._queue:
                self._play_time = None
                return self._left_pos.copy(), self._right_pos.copy(), self._grip_pos.copy()
            self._start_chunk(t_now)
            self._play_time = t_now

        while self._active is not None and self._deadline is not None and t_now >= self._deadline:
            boundary = self._deadline
            assert self._seg_l1 is not None and self._seg_r1 is not None and self._seg_g1 is not None
            self._left_pos = self._seg_l1.copy()
            self._right_pos = self._seg_r1.copy()
            self._grip_pos = self._seg_g1.copy()

            if self._ramping:
                self._ramping = False
                if self._active.left_poses.shape[0] <= 1:
                    n_rows = int(self._active.left_poses.shape[0])
                    self.events.append((self._active.identity, n_rows, n_rows, boundary))
                    self._active = None
                    self._deadline = None
                    self._locked_left = None
                    self._locked_right = None
                    if self._queue:
                        self._start_chunk(boundary)
                else:
                    self._setup_row_segment(boundary)
            else:
                self._row += 1
                n_rows = int(self._active.left_poses.shape[0])
                self.events.append((self._active.identity, self._row, n_rows, boundary))
                if self._row >= n_rows:
                    self._active = None
                    self._deadline = None
                    self._locked_left = None
                    self._locked_right = None
                    if self._queue:
                        self._start_chunk(boundary)
                else:
                    self._setup_row_segment(boundary)

        if self._active is not None and self._deadline is not None:
            dur = self._deadline - self._seg_t
            frac = float(np.clip((t_now - self._seg_t) / dur, 0.0, 1.0)) if dur > 0.0 else 1.0
            assert (
                self._seg_l0 is not None
                and self._seg_l1 is not None
                and self._seg_r0 is not None
                and self._seg_r1 is not None
                and self._seg_g0 is not None
                and self._seg_g1 is not None
            )
            self._left_pos = (
                self._locked_left.copy()
                if self._locked_left is not None
                else _interp_pose_xyzw(self._seg_l0, self._seg_l1, frac)
            )
            self._right_pos = (
                self._locked_right.copy()
                if self._locked_right is not None
                else _interp_pose_xyzw(self._seg_r0, self._seg_r1, frac)
            )
            self._grip_pos = (1.0 - frac) * self._seg_g0 + frac * self._seg_g1
        elif not self._queue:
            self._play_time = None

        return self._left_pos.copy(), self._right_pos.copy(), self._grip_pos.copy()


def _frame_to_q16(frame: dict[str, Any]) -> np.ndarray:
    left = np.asarray(frame["left_arm"], dtype=np.float64).reshape(7)
    right = np.asarray(frame["right_arm"], dtype=np.float64).reshape(7)
    widths = frame.get("gripper_widths_m")
    if not frame.get("feedback_valid", True) or widths is None or len(widths) != 2:
        raise ValueError(str(frame.get("feedback_error") or "invalid gripper feedback"))
    if not np.isfinite(np.r_[left, right, widths]).all():
        raise ValueError("nonfinite feedback")
    q16 = np.empty(16, dtype=np.float64)
    q16[0:7] = left
    q16[7] = sdk_width_to_ora_grip(float(widths[0]))
    q16[8:15] = right
    q16[15] = sdk_width_to_ora_grip(float(widths[1]))
    return q16


def _compile_g1_robot_only_model(
    xml_path: str | Path,
    *,
    leg_q: npt.ArrayLike,
    head_q: npt.ArrayLike,
    q16: npt.ArrayLike,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile robot-only MuJoCo model for real-G1 3D mirroring (no sim table/blocks/tray)."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.visual.global_.offwidth = 2560
    spec.visual.global_.offheight = 1600
    for geom in spec.geoms:
        if (geom.name or "").lower() == "floor":
            geom.material = ""
            geom.rgba = [0.88, 0.88, 0.86, 1.0]
    model = spec.compile()
    data = mujoco.MjData(model)
    set_pose_and_sync_state(
        model,
        data,
        np.asarray(q16, dtype=np.float64),
        leg_q=np.asarray(leg_q, dtype=np.float64),
        head_q=np.asarray(head_q, dtype=np.float64),
    )
    return model, data


def _build_camera_pipeline(
    cfg: StationConfig,
    *,
    camera_profile: str = "yam_box",
    head_tilt_deg: float | None = None,
    head_f_new: float | None = None,
    head_cx: float | None = None,
    head_cy: float | None = None,
    left_wrist_rot: int | None = None,
    right_wrist_rot: int | None = None,
) -> G1CameraPipeline:
    if camera_profile not in CAMERA_PROFILES:
        avail = ", ".join(sorted(CAMERA_PROFILES))
        raise ValueError(f"Unknown camera_profile {camera_profile!r} (available: {avail})")
    if camera_profile == "yam_box":
        pipeline = G1CameraPipeline.from_config(cfg)
        if (
            head_f_new is not None
            or head_tilt_deg is not None
            or head_cx is not None
            or head_cy is not None
        ):
            pipeline.set_head_rectify(
                f_new=head_f_new,
                tilt_down_deg=head_tilt_deg,
                cx_new=head_cx,
                cy_new=head_cy,
            )
        if left_wrist_rot is not None or right_wrist_rot is not None:
            pipeline.set_wrist_rotation(left_deg=left_wrist_rot, right_deg=right_wrist_rot)
        return pipeline

    hc = cfg.head_camera
    wc = cfg.wrist_camera
    top_h, top_w, _ = CAMERA_PROFILES[camera_profile][0]
    w_h, w_w, _ = CAMERA_PROFILES[camera_profile][1]
    scale_x = top_w / float(hc.out_width)
    scale_y = top_h / float(hc.out_height)
    scale = max(scale_x, scale_y)
    f_val = float(hc.f_new) * scale if head_f_new is None else float(head_f_new)
    tilt_val = float(hc.tilt_down_deg) if head_tilt_deg is None else float(head_tilt_deg)
    cx_val = (
        (None if hc.cx_new is None else float(hc.cx_new) * scale_x)
        if head_cx is None
        else float(head_cx)
    )
    cy_val = (
        (None if hc.cy_new is None else float(hc.cy_new) * scale_y)
        if head_cy is None
        else float(head_cy)
    )
    calib = HeadFisheyeCalib(
        K=np.array(hc.K, dtype=np.float64),
        D=np.array(hc.D, dtype=np.float64),
        src_size=(hc.width, hc.height),
        f_new=f_val,
        tilt_down_deg=tilt_val,
        out_size=(top_w, top_h),
        cx_new=cx_val,
        cy_new=cy_val,
    )
    l_rot = wc.left_rotate_deg if left_wrist_rot is None else int(left_wrist_rot)
    r_rot = wc.right_rotate_deg if right_wrist_rot is None else int(right_wrist_rot)
    return G1CameraPipeline(
        head_calib=calib,
        wrist_out_size=(w_w, w_h),
        left_rotate_deg=l_rot,
        right_rotate_deg=r_rot,
    )


class GalbotG1RealStation:
    """Real Galbot G1 StationAdapter over HpuBridgeClient (readonly / Track 2 / Track 1)."""

    name = "Galbot G1 Real"
    rec_tap: Callable[..., Any] | None = None
    on_phase: Callable[[str], None] | None = None

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        hpu_url: str | None = None,
        readonly: bool = True,
        track: str | None = None,
        batch: bool = False,
        leg_profile: str | None = None,
        head_tilt_deg: float | None = None,
        head_f_new: float | None = None,
        head_cx: float | None = None,
        head_cy: float | None = None,
        left_wrist_rot: int | None = None,
        right_wrist_rot: int | None = None,
        camera_profile: str = "yam_box",
        view: bool = True,
        view_port: int | None = None,
        guardrail_mode: str = "dry_run",
        task: str = "tabletop_pick_place",
        seed: int = 0,
        preset: str = "real",
        xml_path: str | Path | None = None,
        connect_timeout_s: float = INIT_CONNECT_TIMEOUT_S,
        settle_s: float = 1.0,
        max_playback_speed: float = 1.0,
        z_margin: float | None = None,
        min_inter_arm_dist: float | None = None,
    ) -> None:
        self.cfg: StationConfig = load_station_config(config_path)
        self.max_playback_speed: float = float(np.clip(float(max_playback_speed), MIN_PLAYBACK_SPEED, 1.0))
        self.task = self._check_task(task or "tabletop_pick_place")
        self.prompt = TASKS[self.task]
        self.seed = int(seed)
        if preset != "real":
            raise ValueError(f"Unknown preset {preset!r} (this station supports: 'real')")
        self.preset_name = "real"
        self.sim_clock = "realtime"

        self.readonly: bool = bool(readonly)
        selected_track = str(self.cfg.track if track is None else track)
        if selected_track not in ("track2", "track1"):
            raise ValueError(f"Unknown track {selected_track!r} (expected 'track2' or 'track1')")
        self.track: str = selected_track
        self.batch: bool = bool(batch)
        self.hpu_url: str = str(self.cfg.hpu_url if hpu_url is None else hpu_url)

        profile = str(self.cfg.leg_profile if leg_profile is None else leg_profile)
        if profile not in self.cfg.leg_profiles:
            avail = ", ".join(sorted(self.cfg.leg_profiles))
            raise ValueError(f"Unknown leg_profile {profile!r} (available: {avail})")
        self.leg_profile = profile
        leg_q_cfg = np.asarray(self.cfg.leg_profiles[profile], dtype=np.float64)
        head_q_cfg = np.asarray(self.cfg.head_q, dtype=np.float64)
        home_q16 = np.asarray(
            self.cfg.home_profiles.get(profile, self.cfg.home_profiles["raised"]),
            dtype=np.float64,
        )
        self._home_q16: np.ndarray = home_q16.copy()
        self.delta_t: np.ndarray = np.asarray(self.cfg.delta_t, dtype=np.float64)

        z_table_eff = float(self.cfg.z_table_g1)
        if self.track == "track1" and self.cfg.track1_wbc.z_table_sdk_m is not None:
            z_table_eff = float(self.cfg.track1_wbc.z_table_sdk_m)
        if guardrail_mode == "dry_run":
            g_cfg = GuardrailConfig.for_real_dry_run(z_table_g1=z_table_eff)
        elif guardrail_mode == "tabletop":
            g_cfg = GuardrailConfig.for_real_tabletop(z_table_g1=z_table_eff)
        else:
            raise ValueError(f"Unknown guardrail_mode {guardrail_mode!r} (expected 'dry_run' or 'tabletop')")
        # Use configured watchdog thresholds in both real profiles.
        for name in ("tracking_error_rad", "tracking_error_duration_s", "overspeed_rad_s",
                     "overspeed_duration_s", "heartbeat_timeout_s", "wbc_leg_drift_rad",
                     "wbc_head_drift_rad"):
            value = float(self.cfg.guardrails[name])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid guardrail threshold {name}")
            setattr(g_cfg, name, value)
        if self.track == "track1" and "track1_finger_clearance_m" in self.cfg.guardrails:
            gap = self.cfg.guardrails["track1_finger_clearance_m"]
            if not 0.010 <= gap <= 0.25:
                raise ValueError("track1_finger_clearance_m must be between 0.010 and 0.25 m")
            # Local clearance applies to the whole tool. The HPU can require
            # an independently higher floor for mount and grasp.
            g_cfg.track1_finger_clearance_m = gap
            g_cfg.z_margin = gap
        if z_margin is not None:
            zm = float(z_margin)
            if not math.isfinite(zm) or not (0.005 <= zm <= 0.25):
                raise ValueError(f"z_margin must be between 0.005 and 0.25 m, got {z_margin}")
            g_cfg.z_margin = zm
        if min_inter_arm_dist is not None:
            iad = float(min_inter_arm_dist)
            if not math.isfinite(iad) or not (0.03 <= iad <= 0.30):
                raise ValueError(f"min_inter_arm_dist must be between 0.03 and 0.30 m, got {min_inter_arm_dist}")
            g_cfg.min_inter_arm_dist = iad
        self.guardrail_mode = guardrail_mode
        self.guardrails = SafetyGuardrails(g_cfg)
        self.watchdog = WatchdogMonitor(g_cfg)
        self._speed_cap_warned: bool = False
        self.guardrail_mismatch_warnings: list[str] = []

        if camera_profile not in CAMERA_PROFILES:
            avail = ", ".join(sorted(CAMERA_PROFILES))
            raise ValueError(f"Unknown camera_profile {camera_profile!r} (available: {avail})")
        self.camera_profile: str = str(camera_profile)
        self.top_shape, self.wrist_shape = CAMERA_PROFILES[self.camera_profile]
        self.camera_pipeline: G1CameraPipeline = _build_camera_pipeline(
            self.cfg,
            camera_profile=self.camera_profile,
            head_tilt_deg=head_tilt_deg,
            head_f_new=head_f_new,
            head_cx=head_cx,
            head_cy=head_cy,
            left_wrist_rot=left_wrist_rot,
            right_wrist_rot=right_wrist_rot,
        )

        # Connect to HPU bridge and wait for initial frame with valid state + 3 JPEGs.
        self.client = HpuBridgeClient(self.hpu_url, timeout_s=min(3.0, max(0.5, float(connect_timeout_s))))
        try:
            init_frame = self._wait_initial_frame(timeout_s=float(connect_timeout_s))
            self.hpu_info: dict[str, Any] = self._fetch_info()
            self.hpu_readonly: bool = bool(self.hpu_info.get("readonly", init_frame.get("readonly", True)))
            self.wbc_ready: bool = bool(self.hpu_info.get("wbc_ready", init_frame.get("wbc_ready", False)))

            if not self.readonly:
                if self.hpu_readonly:
                    raise RuntimeError(
                        f"HPU bridge at {self.hpu_url} is running with --readonly; "
                        "restart the HPU bridge with --enable-control before enabling live control."
                    )
                res = self.client.request("set_track", track=self.track)
                if not res.get("ok", False):
                    err = res.get("error") or res
                    raise RuntimeError(f"Failed to select track={self.track!r} on HPU bridge: {err}")
                if "wbc_ready" in res:
                    self.wbc_ready = bool(res["wbc_ready"])
                if isinstance(res.get("safety"), dict):
                    self.hpu_info["safety"] = res["safety"]
            if self.track == "track1":
                if not self.wbc_ready:
                    raise RuntimeError("Track 1 requires SDK end-effector feedback (wbc_ready=False)")
                self._set_wbc_start(wbc_mount_poses(init_frame))
        except Exception:
            with contextlib.suppress(Exception):
                self.client.close()
            raise

        self.name = f"Galbot G1 Real ({self.track}, {'readonly' if self.readonly else 'live'})"

        hpu_safety = self.hpu_info.get("safety") or {}
        if isinstance(hpu_safety, dict) and hpu_safety:
            hpu_zf = _hpu_z_floor_for_track(hpu_safety, self.track, g_cfg.z_floor)
            if hpu_zf > g_cfg.z_floor + 1e-4:
                self.guardrail_mismatch_warnings.append(
                    f"HPU z_floor ({hpu_zf:.3f} m) > PC z_floor ({g_cfg.z_floor:.3f} m); "
                    "using the higher floor"
                )
            if self.track == "track1":
                hpu_tcp = hpu_safety.get("max_tcp_step_m")
                if isinstance(hpu_tcp, (int, float)) and float(hpu_tcp) < g_cfg.max_tcp_step_m - 1e-4:
                    self.guardrail_mismatch_warnings.append(
                        f"HPU max_tcp_step_m ({float(hpu_tcp):.3f} m) < PC max_tcp_step_m ({g_cfg.max_tcp_step_m:.3f} m); "
                        "pass matching --max-tcp-step-m to HPU bridge"
                    )
            else:
                hpu_j = hpu_safety.get("max_joint_step_rad")
                pc_j_eff = min(g_cfg.max_joint_step_rad, 0.07)
                if isinstance(hpu_j, (int, float)) and float(hpu_j) < pc_j_eff - 1e-4:
                    self.guardrail_mismatch_warnings.append(
                        f"HPU max_joint_step_rad ({float(hpu_j):.3f} rad) < PC lead limit ({pc_j_eff:.3f} rad); "
                        "pass matching --max-joint-step-rad to HPU bridge"
                    )
            hpu_iad = hpu_safety.get("min_inter_arm_dist")
            if isinstance(hpu_iad, (int, float)) and float(hpu_iad) > g_cfg.min_inter_arm_dist + 1e-4:
                self.guardrail_mismatch_warnings.append(
                    f"HPU min_inter_arm_dist ({float(hpu_iad):.3f} m) > PC min_inter_arm_dist ({g_cfg.min_inter_arm_dist:.3f} m); "
                    "pass matching --min-inter-arm-dist to HPU bridge"
                )

        if self.track == "track2" and isinstance(hpu_safety, dict):
            # The HPU cannot independently verify Cartesian geometry for joint
            # commands. Apply its stricter geometric limits on the PC as well.
            hpu_zf_t2 = _hpu_z_floor_for_track(hpu_safety, "track2", g_cfg.z_floor)
            g_cfg.z_margin = max(g_cfg.z_margin, hpu_zf_t2 - g_cfg.z_table_g1)
            for name in ("workspace_x_min", "torso_x_max", "torso_y_abs", "min_inter_arm_dist"):
                setattr(g_cfg, name, max(getattr(g_cfg, name), float(hpu_safety.get(name, getattr(g_cfg, name)))))
            for name in ("workspace_x_max", "workspace_y_abs", "workspace_z_max"):
                setattr(g_cfg, name, min(getattr(g_cfg, name), float(hpu_safety.get(name, getattr(g_cfg, name)))))

        effective_floor = max(g_cfg.z_floor, _hpu_z_floor_for_track(hpu_safety, self.track, g_cfg.z_floor))
        print(
            f"[g1-real] track={self.track} readonly={self.readonly} guardrail_mode={self.guardrail_mode} "
            f"camera_profile={self.camera_profile} "
            f"z_floor={effective_floor:.4f}m table_z={g_cfg.z_table_g1:.4f}m "
            f"max_playback_speed={self.max_playback_speed:.2f}x "
            f"max_tcp_step_m={g_cfg.max_tcp_step_m:.3f}m min_inter_arm_dist={g_cfg.min_inter_arm_dist:.3f}m",
            flush=True,
        )
        if not self.readonly:
            for warn in self.guardrail_mismatch_warnings:
                print(f"[g1-real][WARN] {warn}", flush=True)

        leg_q_meas = np.asarray(init_frame["leg_q"], dtype=np.float64).reshape(5)
        head_q_meas = np.asarray(init_frame["head_q"], dtype=np.float64).reshape(2)
        q16_meas = _frame_to_q16(init_frame)
        self._leg_q_ref: np.ndarray = leg_q_meas.copy()
        self._head_q_ref: np.ndarray = head_q_meas.copy()
        self._leg_q_meas: np.ndarray = leg_q_meas.copy()
        self._head_q_meas: np.ndarray = head_q_meas.copy()
        self._q16_meas: np.ndarray = q16_meas.copy()
        self._latest_frame: dict[str, Any] = init_frame
        self._img_cache_key: tuple[Any, ...] | None = None
        self._img_cache: list[np.ndarray] | None = None

        self.calibration_warnings: list[str] = []
        self.sensor_calibration: dict[str, Any] = {}
        try:
            result = self.client.request("get_calibration", timeout_s=1.0)
            if result.get("ok"):
                self.sensor_calibration = result.get("calibration") or {}
        except Exception as exc:
            self.calibration_warnings.append(f"SDK camera calibration unavailable: {exc}")
        # YAM's crop is vertically asymmetric. Record the effective mismatch and
        # report coverage so a principal-point change can be validated with landmarks.
        if self.camera_profile == "yam_box":
            top = PRESETS["real"]["camera_pipeline"][0]
            h, w = top["render"]
            crop_x, crop_y, _, _ = top["crop"]
            reference = np.array([w/2-crop_x, h/2-crop_y])
            actual = self.camera_pipeline.top.K_new[:2, 2]
            if np.linalg.norm(actual-reference) > 1.0:
                self.calibration_warnings.append(f"head rectified principal point {actual.tolist()} differs from "
                                                 f"YAM crop reference {reference.tolist()}")
        if self.camera_pipeline.top.coverage()["valid_ratio"] < .99:
            self.calibration_warnings.append("head rectification coverage below 99%")
        for idx, (m, c) in enumerate(zip(leg_q_meas, leg_q_cfg)):
            if abs(float(m - c)) > CALIB_WARN_RAD:
                self.calibration_warnings.append(
                    f"leg_joint{idx + 1} measured {m:.4f} rad deviates from config {c:.4f} rad ({m - c:+.4f} rad)"
                )
        for idx, (m, c) in enumerate(zip(head_q_meas, head_q_cfg)):
            if abs(float(m - c)) > CALIB_WARN_RAD:
                self.calibration_warnings.append(
                    f"head_joint{idx + 1} measured {m:.4f} rad deviates from config {c:.4f} rad ({m - c:+.4f} rad)"
                )

        ik_xml = DEFAULT_G1_XML if xml_path is None else Path(xml_path)
        self.kin = G1ArmIK7DoF(
            xml_path=ik_xml,
            leg_q=leg_q_cfg,
            head_q=head_q_cfg,
            delta_t=self.delta_t,
            control_dt=CONTROL_DT,
            home_q16=self._home_q16,
        )
        # Always synchronize IK base pose with measured leg/head joints from HPU.
        self.kin.update_base_pose(leg_q_meas, head_q_meas, delta_t=self.delta_t, home_q16=self._home_q16)
        self._finger_envelopes = self.kin.finger_envelopes() if self.track == "track1" else None
        self.ik_bounds = self.kin.bounds16
        self.bounds = self.ik_bounds

        # Live robot-only MuJoCo 3D mirror updated from measured real joints (no fake sim table/blocks/tray).
        self.view_model, self.view_data = _compile_g1_robot_only_model(
            ik_xml,
            leg_q=leg_q_meas,
            head_q=head_q_meas,
            q16=q16_meas,
        )
        self._bind_view_indices(self.view_model)
        self.view: G1StationView | None = G1StationView() if view else None
        self.viser: G1ViserView | None = None
        if self.view is not None:
            self.view.bind(self.view_model)
            if view_port is not None:
                self.viser = G1ViserView(
                    port=int(view_port),
                    camera=self.view.home,
                    on_camera=self.view.follow,
                    pose=self._pose,
                )
                self.view.on_aim = self.viser.aim

        self.lock = threading.RLock()
        self.post = ThreadPoolExecutor(1, thread_name_prefix="g1-real-post")
        self.timing: dict[str, Any] = {}
        self.last_dry_run: dict[str, Any] | None = None
        self.speed: float = 1.0
        self.chunk_shown: bool = True
        self.gravity_mode: bool = self.readonly
        self._intentional_hpu_hold: bool = False
        self._hpu_resumed_at_s: float = 0.0
        self._homing_rpc_active: bool = False
        self.lease: bool = False

        self.hold_q16: np.ndarray = q16_meas.copy()
        self._prev_cmd16: np.ndarray = q16_meas.copy()
        self._accepted_cmd16 = q16_meas.copy()
        self._tick_acks: list[dict[str, Any]] = []
        self._feedback_source_ts = None
        self._feedback_source_received_s = None
        self._feedback_stall_since: list[float | None] = [None, None]
        self._last_feedback_value = q16_meas.copy()
        self.track1_max_anchor_age_s: float = TRACK1_STALE_ANCHOR_S
        self._anchor_ts: float | None = None
        self._anchor_mounts: np.ndarray | None = None
        self._anchor_source_job: float | None = None
        self._anchor_version: int = 0
        self._job_meta: dict[float, dict[str, Any]] = {}
        self._last_wbc_feedback: np.ndarray | None = None
        self._wbc_stall_since: list[float | None] = [None, None]
        self._wbc_tracking_err_since: list[float | None] = [None, None]
        self._wbc_tracking_max_pos_m: float = 0.0
        self._wbc_tracking_max_rot_deg: float = 0.0
        self.control_record = None
        self._last_sent_grip_m: list[float | None] = [None, None]
        self._batch_sent_ids: set[float] = set()

        self._wbc_player: _Track1PosePlayer | None = None

        self.engine: FOHChunkPlayer | None = None
        self.homing: QuinticRamp | None = None
        self._home_sample_t = 0.0
        self._home_finish_t: float | None = None
        self.home_done: Future | None = None
        self.jobs: dict[float, Job] = {}
        self.pending: collections.deque[Job] = collections.deque()

        self.tail: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.anchor20: np.ndarray | None = None
        self.idle_since: float | None = None
        self.last_identity: float = 0.0
        self.had_started: bool = False
        self.underflows: int = 0
        self._phase: Any = None
        self._settled: bool = True
        self._settle_s: float = max(0.0, float(settle_s))
        self._start_mono_s: float = time.monotonic()
        self._stop = False
        self._hpu_hold_sent_for_version: int = -1

        self.metrics: dict[str, Any] = self._build_metrics()

        if self.viser is not None:
            self._show(wait=True)

        self.thread = threading.Thread(target=self._control_loop, name="g1-real-ctrl", daemon=True)
        self.thread.start()

    @property
    def fault_version(self) -> int:
        return self.watchdog.fault_version

    @staticmethod
    def _check_task(task: str) -> str:
        if task not in TASKS:
            raise ValueError(f"Unknown task {task!r} (available: {', '.join(sorted(TASKS))})")
        return task

    def _wait_initial_frame(self, timeout_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + max(0.5, timeout_s)
        while time.monotonic() < deadline:
            frame = self.client.latest_frame()
            if (
                frame is not None
                and frame.get("blobs")
                and len(frame["blobs"]) == 3
                and frame.get("feedback_valid", True)
                and len(frame.get("left_arm", [])) == 7
                and len(frame.get("gripper_widths_m", [])) == 2
                and frame.get("left_arm") is not None
                and len(frame.get("right_arm", [])) == 7
                and frame.get("leg_q") is not None
                and frame.get("head_q") is not None
            ):
                return frame
            time.sleep(0.01)
        raise ConnectionError(
            f"Could not receive initial 3-camera frame/state from HPU bridge at {self.hpu_url} "
            f"within {timeout_s:.1f}s. Verify the HPU bridge server is running (see scripts/deploy_hpu_bridge.sh) "
            "and check --hpu-url / firewall."
        )

    def _fetch_info(self) -> dict[str, Any]:
        try:
            res = self.client.request("get_info", timeout_s=6.0)
            if isinstance(res, dict):
                if isinstance(res.get("info"), dict):
                    out = dict(res["info"])
                    for key in ("readonly", "wbc_ready", "safety"):
                        if key not in out and key in res:
                            out[key] = res[key]
                    return out
                return res
        except Exception as exc:
            raise ConnectionError(f"Failed get_info RPC on HPU bridge {self.hpu_url}: {exc}") from exc
        return {}

    def _bind_view_indices(self, model: mujoco.MjModel) -> None:
        self._v_leg_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in LEG_JOINTS], dtype=np.int32)
        self._v_head_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in HEAD_JOINTS], dtype=np.int32)
        self._v_l_arm_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in LEFT_ARM_JOINTS], dtype=np.int32)
        self._v_r_arm_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in RIGHT_ARM_JOINTS], dtype=np.int32)
        self._v_grip_qpos = np.array([model.jnt_qposadr[model.joint(n).id] for n in GRIPPER_JOINTS], dtype=np.int32)
        self._v_followers: tuple[list[tuple[int, float]], list[tuple[int, float]]] = (
            [
                (int(model.jnt_qposadr[model.joint(f"left_gripper_{sfx}").id]), ratio)
                for sfx, ratio in _FOLLOWER_RATIOS
            ],
            [
                (int(model.jnt_qposadr[model.joint(f"right_gripper_{sfx}").id]), ratio)
                for sfx, ratio in _FOLLOWER_RATIOS
            ],
        )

    def _sync_view_data_locked(self) -> None:
        self.view_data.qpos[self._v_leg_qpos] = self._leg_q_meas
        self.view_data.qpos[self._v_head_qpos] = self._head_q_meas
        self.view_data.qpos[self._v_l_arm_qpos] = self._q16_meas[0:7]
        self.view_data.qpos[self._v_r_arm_qpos] = self._q16_meas[8:15]
        for arm_idx, g_idx in enumerate((7, 15)):
            q_grip = ora_grip_to_mujoco(float(self._q16_meas[g_idx]))
            self.view_data.qpos[self._v_grip_qpos[arm_idx]] = q_grip
            for adr, ratio in self._v_followers[arm_idx]:
                self.view_data.qpos[adr] = ratio * q_grip

    def _build_metrics(self) -> dict[str, Any]:
        fps_raw = self.client.camera_fps()
        if isinstance(fps_raw, dict):
            fps_list = [round(float(fps_raw.get(k, 0.0)), 1) for k in ("top", "left_wrist", "right_wrist")]
        else:
            fps_list = [round(float(x), 1) for x in fps_raw]
        out = {
            "sim_clock": "realtime",
            "readonly": bool(self.readonly),
            "track": self.track,
            "batch": bool(self.batch),
            "wbc_ready": bool(self.wbc_ready),
            "underflows": int(self.underflows),
            "gravity": bool(self.gravity_mode),
            "faults": len(self.watchdog.faults),
            "camera_fps": fps_list,
            "calibration_warnings": len(self.calibration_warnings),
            "fault_detail": self.watchdog.fault_state()["faults"],
            "command_completion": "playback_and_sdk_acceptance",
            "joint_tracking_max_rad": float(np.max(np.abs((self._prev_cmd16-self._q16_meas)[np.r_[0:7, 8:15]]))),
        }
        if self.track == "track1":
            out["wbc_tracking_max_pos_m"] = float(self._wbc_tracking_max_pos_m)
            out["wbc_tracking_max_rot_deg"] = float(self._wbc_tracking_max_rot_deg)
        return out

    def _send_hpu_hold(self, reason: str) -> None:
        """Issue immediate hold RPC to HPU when live control is enabled."""
        if self.readonly:
            return
        with self.lock:
            self._intentional_hpu_hold = True
        with contextlib.suppress(Exception):
            self.client.request("hold", timeout_s=1.0, reason=reason)

    def _release_intentional_hpu_hold(self) -> None:
        """Clear an intentional idle/gravity hold on the HPU bridge before resuming live control."""
        if self.readonly or not self._intentional_hpu_hold or not self.client.connected:
            return
        try:
            res = self.client.request("resume", timeout_s=2.0)
            if isinstance(res, dict) and res.get("ok") and not res.get("held"):
                with self.lock:
                    self._intentional_hpu_hold = False
                    self._hpu_resumed_at_s = time.monotonic()
                    live = dict(self.watchdog.live)
                    live.pop("hpu_bridge", None)
                    self.watchdog.update_live(live)
        except Exception:
            pass

    def _clear_anchor_locked(self) -> None:
        self.anchor20 = None
        self._anchor_ts = None
        self._anchor_mounts = None
        self._anchor_source_job = None
        self._anchor_version += 1
        self._wbc_stall_since = [None, None]
        self._wbc_tracking_err_since = [None, None]

    def _drop_jobs_locked(self, reason: str) -> None:
        for job in list(self.jobs.values()) + list(self.pending):
            for fut in (job.started, job.done):
                if not fut.done():
                    fut.set_result(None)
        self.jobs.clear()
        self.pending.clear()
        self._job_meta.clear()
        self._batch_sent_ids.clear()
        if self.home_done is not None and not self.home_done.done():
            self.home_done.set_result(False)
        self.home_done = None
        del reason

    def _fail_jobs_locked(self, exc: Exception) -> None:
        for job in list(self.jobs.values()) + list(self.pending):
            for fut in (job.started, job.done):
                if not fut.done():
                    fut.set_exception(exc)
        self.jobs.clear()
        self.pending.clear()
        self._job_meta.clear()
        self._batch_sent_ids.clear()
        if self.home_done is not None and not self.home_done.done():
            self.home_done.set_exception(exc)
        self.home_done = None

    def _process_frame(self, frame: dict[str, Any]) -> tuple[list[np.ndarray], np.ndarray, float]:
        blobs = frame.get("blobs")
        if blobs is None or len(blobs) != 3:
            raise RuntimeError("HPU frame missing 3 JPEG camera blobs")
        frame_ts = tuple(frame.get("frame_ts") or (0.0, 0.0, 0.0))
        q16 = _frame_to_q16(frame)
        t_copy = float(frame.get("recv_ts", time.monotonic()))
        with self.lock:
            if self._img_cache is not None and self._img_cache_key == frame_ts:
                return list(self._img_cache), q16, t_copy
        images = self.camera_pipeline.process_jpegs(list(blobs))
        with self.lock:
            self._img_cache_key = frame_ts
            self._img_cache = list(images)
        return images, q16, t_copy

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "frame": self._latest_frame,
            "fault_version": self.watchdog.fault_version,
            "q16": self._q16_meas.copy(),
            "leg_q": self._leg_q_meas.copy(),
            "head_q": self._head_q_meas.copy(),
            "t_copy": float(self._latest_frame.get("recv_ts", time.monotonic())),
            "metrics": self._build_metrics(),
        }

    # Control thread (30 Hz) ----------------------------------------------------------------------------------
    def _control_loop(self) -> None:
        self._start_mono_s = time.monotonic()
        next_tick = time.monotonic()
        while not self._stop:
            now = time.monotonic()
            self._tick_acks = []
            state_pkt = self.client.latest_state()
            frame = self.client.latest_frame()
            telemetry = state_pkt if state_pkt is not None else frame
            need_hold_reason: str | None = None
            finished_home: Future | None = None

            if telemetry is not None:
                wbc_meas: np.ndarray | None = None
                try:
                    q16_meas = _frame_to_q16(telemetry)
                    if self.track == "track1":
                        wbc_meas = wbc_mount_poses(telemetry)
                    leg_q_meas = np.asarray(telemetry["leg_q"], dtype=np.float64).reshape(5)
                    head_q_meas = np.asarray(telemetry["head_q"], dtype=np.float64).reshape(2)
                except Exception as exc:
                    q16_meas = None
                    leg_q_meas = None
                    head_q_meas = None
                    wbc_meas = None
                    with self.lock:
                        if "hpu_frame" not in self.watchdog.faults:
                            need_hold_reason = self._stop_motion_locked(f"invalid HPU telemetry: {exc}", "hpu_frame", active=True)
                        self.metrics = self._build_metrics()
                        if self.control_record is not None:
                            self.control_record({"t": now, "feedback_valid": False,
                                                 "faults": self.watchdog.fault_state()["faults"]})
                else:
                    in_settle = (now - self._start_mono_s) < self._settle_s
                    if frame is not None:
                        frame_ts = list(frame.get("frame_ts") or [None, None, None])
                        frame_recv_ts = float(frame.get("recv_ts", now))
                        local_frame_times = [
                            (now if in_settle else frame_recv_ts) if ts is not None else None for ts in frame_ts
                        ]
                    else:
                        local_frame_times = [now, now, now] if in_settle else [None, None, None]

                    state_recv_ts = float(telemetry.get("recv_ts", now))
                    source_ts = telemetry.get("feedback_ts")
                    if source_ts is not None and source_ts != self._feedback_source_ts:
                        self._feedback_source_ts = source_ts
                        self._feedback_source_received_s = state_recv_ts
                    feedback_ts = now if in_settle else self._feedback_source_received_s
                    hb_ts = now if in_settle else self.client.last_heartbeat_s

                    with self.lock:
                        if frame is not None:
                            self._latest_frame = frame
                        self._q16_meas = q16_meas
                        self._leg_q_meas = leg_q_meas
                        self._head_q_meas = head_q_meas
                        self._sync_view_data_locked()

                        actively_commanding = (
                            (not self.readonly)
                            and (self.track == "track2")
                            and self.lease
                            and (not self.gravity_mode)
                            and (not self.watchdog.held)
                            and (self.engine is not None or self.homing is not None)
                        )
                        if not actively_commanding:
                            self._prev_cmd16 = q16_meas.copy()
                            self.hold_q16 = q16_meas.copy()
                            self._accepted_cmd16 = q16_meas.copy()
                        q_cmd_check = self._prev_cmd16 if actively_commanding else None
                        live = self.watchdog.check_real_safety(
                            now,
                            q16_meas,
                            local_frame_times,
                            feedback_ts,
                            q_cmd=q_cmd_check,
                            leg_q=leg_q_meas,
                            leg_q_ref=None if self._homing_rpc_active else self._leg_q_ref,
                            head_q=head_q_meas,
                            head_q_ref=None if self._homing_rpc_active else self._head_q_ref,
                            last_heartbeat_s=hb_ts,
                            track=self.track,
                        )
                        for arm, indices in enumerate((slice(0, 7), slice(8, 15))):
                            unchanged = np.array_equal(q16_meas[indices], self._last_feedback_value[indices])
                            movement_requested = actively_commanding and np.max(
                                np.abs(self._prev_cmd16[indices]-q16_meas[indices])) > .015
                            if unchanged and movement_requested:
                                since = self._feedback_stall_since[arm]
                                if since is None:
                                    self._feedback_stall_since[arm] = now
                                elif now-since >= .35:
                                    self.watchdog.latch_fault("feedback_stalled",
                                        f"arm {arm} unchanged during requested movement", active=True)
                            else:
                                self._feedback_stall_since[arm] = None
                        prev_q16_feedback = self._last_feedback_value.copy()
                        self._last_feedback_value = q16_meas.copy()
                        track1_active = (
                            (not self.readonly)
                            and (self.track == "track1")
                            and self.lease
                            and (not self.gravity_mode)
                            and (not self.watchdog.held)
                            and (self._wbc_player is not None)
                            and (self._wbc_player.active_identity is not None or self._wbc_player.nq > 0)
                        )
                        if track1_active and wbc_meas is not None:
                            wbc_cmd = (self._wbc_hold_left, self._wbc_hold_right)
                            max_pos_err = 0.0
                            max_rot_deg = 0.0
                            for arm_idx, q_slice in ((0, slice(0, 7)), (1, slice(8, 15))):
                                pos_err = float(np.linalg.norm(wbc_cmd[arm_idx][:3] - wbc_meas[arm_idx][:3]))
                                rot_err = _quat_angle_xyzw(wbc_cmd[arm_idx][3:7], wbc_meas[arm_idx][3:7])
                                max_pos_err = max(max_pos_err, pos_err)
                                max_rot_deg = max(max_rot_deg, math.degrees(rot_err))
                                movement_requested = pos_err > 0.005 or rot_err > math.radians(2.0)
                                wbc_unchanged = (
                                    self._last_wbc_feedback is not None
                                    and float(np.linalg.norm(wbc_meas[arm_idx][:3] - self._last_wbc_feedback[arm_idx][:3])) < 1e-4
                                    and _quat_angle_xyzw(wbc_meas[arm_idx][3:7], self._last_wbc_feedback[arm_idx][3:7]) < 1e-3
                                )
                                q_unchanged = float(np.max(np.abs(q16_meas[q_slice] - prev_q16_feedback[q_slice]))) < 5e-4
                                if movement_requested and wbc_unchanged and q_unchanged:
                                    since = self._wbc_stall_since[arm_idx]
                                    if since is None:
                                        self._wbc_stall_since[arm_idx] = now
                                    elif now - since >= TRACK1_FEEDBACK_STALL_S:
                                        self.watchdog.latch_fault(
                                            "feedback_stalled",
                                            f"track1 arm {arm_idx} feedback unchanged during requested WBC motion "
                                            f"(err={pos_err * 1000:.1f}mm, {math.degrees(rot_err):.1f}deg)",
                                            active=True,
                                        )
                                else:
                                    self._wbc_stall_since[arm_idx] = None

                                if pos_err > TRACK1_TRACKING_ERR_POS_M or rot_err > TRACK1_TRACKING_ERR_ROT_RAD:
                                    t_since = self._wbc_tracking_err_since[arm_idx]
                                    if t_since is None:
                                        self._wbc_tracking_err_since[arm_idx] = now
                                    elif now - t_since >= TRACK1_FEEDBACK_STALL_S:
                                        self.watchdog.latch_fault(
                                            "wbc_tracking_error",
                                            f"track1 arm {arm_idx} not following WBC command "
                                            f"(err={pos_err * 1000:.1f}mm, {math.degrees(rot_err):.1f}deg)",
                                            active=True,
                                        )
                                else:
                                    self._wbc_tracking_err_since[arm_idx] = None
                            self._wbc_tracking_max_pos_m = max_pos_err
                            self._wbc_tracking_max_rot_deg = max_rot_deg
                        else:
                            self._wbc_stall_since = [None, None]
                            self._wbc_tracking_err_since = [None, None]
                        if wbc_meas is not None:
                            self._last_wbc_feedback = wbc_meas.copy()
                        if actively_commanding and (np.max(abs(leg_q_meas-self._leg_q_ref)) > .02
                                                     or np.max(abs(head_q_meas-self._head_q_ref)) > .02):
                            self.watchdog.latch_fault("base_pose_drift", "locked leg/head pose changed", active=True)
                        hpu_faults = telemetry.get("faults") or {}
                        has_hpu_faults = bool(hpu_faults) and state_recv_ts >= self._hpu_resumed_at_s
                        unexpected_hpu_hold = (
                            bool(telemetry.get("held"))
                            and not self._intentional_hpu_hold
                            and not self.gravity_mode
                            and state_recv_ts >= self._hpu_resumed_at_s
                        )
                        if self._homing_rpc_active:
                            pass
                        elif has_hpu_faults or unexpected_hpu_hold:
                            if isinstance(hpu_faults, dict) and hpu_faults:
                                detail = "; ".join(f"{k}: {v}" for k, v in hpu_faults.items())
                            else:
                                detail = str(hpu_faults or "HPU bridge held")
                            self.watchdog.latch_fault("hpu_bridge", detail, active=True)
                            live = dict(self.watchdog.live)
                        elif "hpu_bridge" in self.watchdog.live:
                            live = dict(self.watchdog.live)
                            live.pop("hpu_bridge", None)
                            self.watchdog.update_live(live)

                        if self.watchdog.held:
                            if (
                                not self.readonly
                                and not self._homing_rpc_active
                                and self._hpu_hold_sent_for_version != self.watchdog.fault_version
                            ):
                                self._hpu_hold_sent_for_version = self.watchdog.fault_version
                                need_hold_reason = "; ".join(f"{k}: {v}" for k, v in live.items()) or "watchdog_fault"
                                print(f"[watchdog] latched hold: {need_hold_reason}", flush=True)
                            if self.lease or self.jobs or self.pending or self.home_done is not None or self.anchor20 is not None:
                                detail = "; ".join(f"{f['device']}: {f['detail']}" for f in self.fault_state()["faults"])
                                self._fail_jobs_locked(RuntimeError(f"Station held: {detail}"))
                                self.engine = self._wbc_player = self.homing = None
                                self.tail = self.prev = None
                                self._clear_anchor_locked()
                                self._last_sent_grip_m = [None, None]
                                self.lease = self.had_started = False
                        elif not self.readonly and self.lease and not self.gravity_mode:
                            try:
                                if self.track == "track2":
                                    finished_home, need_hold_reason = self._step_track2_locked(now, q16_meas)
                                else:
                                    finished_home, need_hold_reason = self._step_track1_locked(now, wbc_meas)
                            except Exception as exc:
                                need_hold_reason = self._stop_motion_locked(str(exc), "command")

                        self.metrics = self._build_metrics()
                        tap = self.rec_tap
                        if tap is not None:
                            tap(now, None, q16_to_q14(q16_meas), q16_to_q14(self._accepted_cmd16))
                        if self.control_record is not None:
                            wbc = {} if wbc_meas is None else {
                                "measured_mounts_xyzw": wbc_meas.tolist(),
                                "hold_mounts_xyzw": [self._wbc_hold_left.tolist(), self._wbc_hold_right.tolist()],
                            }
                            self.control_record({"t": now, "measured_q16": q16_meas.tolist(),
                                                 **wbc,
                                                 "planned_q16": self._prev_cmd16.tolist(),
                                                 "accepted_q16": self._accepted_cmd16.tolist(),
                                                 "feedback_ts": telemetry.get("feedback_ts"),
                                                 "feedback_seq": telemetry.get("seq"),
                                                 "sdk": self._tick_acks,
                                                 "active": self.lease and not self.watchdog.held,
                                                 "batch": self.batch,
                                                 "feedback_valid": True,

                                                 "faults": self.watchdog.fault_state()["faults"]})

            if need_hold_reason is not None:
                self._send_hpu_hold(need_hold_reason)
            if finished_home is not None and not finished_home.done():
                finished_home.set_result(True)

            next_tick += CONTROL_DT
            delay = next_tick - time.monotonic()
            if delay > 0.0:
                time.sleep(delay)
            elif delay < -0.05:
                next_tick = time.monotonic()

    def _stop_motion_locked(self, detail: str, device: str, *, active: bool = False) -> str:
        self.watchdog.latch_fault(device, detail, active=active)
        self._fail_jobs_locked(RuntimeError(detail))
        self.engine = self._wbc_player = self.homing = None
        self.tail = self.prev = None
        self._clear_anchor_locked()
        self._last_sent_grip_m = [None, None]
        self.had_started = False
        self.lease = False
        return detail

    def _ack_command(self, op: str, **kwargs) -> dict:
        # Wait for the SDK result before advancing the player or marking a chunk done.
        try:
            res = self.client.request(op, timeout_s=.25, **kwargs)
        except Exception as exc:
            self._tick_acks.append({"op": op, "error": str(exc)})
            raise
        self._tick_acks.append({"op": op, "reply": res})
        if not res.get("ok") or str((res.get("result") or {}).get("status", "")).upper() != "SUCCESS":
            raise RuntimeError(f"{op} rejected: {res}")
        return res

    def _send_grippers_if_needed(self, g_left_ora: float, g_right_ora: float) -> None:
        w_l = ora_grip_to_sdk_width(g_left_ora)
        w_r = ora_grip_to_sdk_width(g_right_ora)
        for idx, (side, width) in enumerate((("left", w_l), ("right", w_r))):
            prev = self._last_sent_grip_m[idx]
            if prev is None or abs(width - prev) > GRIP_SEND_EPS_M:
                self._ack_command(
                    "cmd_gripper",
                    side=side,
                    width_m=float(width),
                    velocity_mps=float(self.cfg.track1_wbc.gripper_velocity_mps),
                    effort=float(self.cfg.track1_wbc.gripper_effort),
                )
                self._last_sent_grip_m[idx] = float(width)
                self._accepted_cmd16[7 if idx == 0 else 15] = g_left_ora if idx == 0 else g_right_ora

    def _clamp_measured_lead(self, q_target: np.ndarray, q_meas: np.ndarray) -> np.ndarray:
        """Keep streamed arm targets within safe carrot lead of measured joints so HPU never faults on PVT lag."""
        hpu_step = float((self.hpu_info.get("safety") or {}).get("max_joint_step_rad", .08))
        max_lead = min(.07, float(self.guardrails.config.max_joint_step_rad)*.9, hpu_step*.85)
        out = q_target.copy()
        arm = np.r_[0:7, 8:15]
        delta = out[arm] - q_meas[arm]
        factor = min(1., max_lead / max(float(np.max(np.abs(delta))), 1e-12))
        out[arm] = np.clip(q_meas[arm] + delta*factor, self.ik_bounds[arm, 0], self.ik_bounds[arm, 1])
        return out

    def _send_track2(self, q_send, q_meas, *, policy=True):
        issue = self.guardrails.check_joint_path(self.kin, q_meas, q_send, policy=policy)
        if issue:
            raise RuntimeError(f"Track 2 executed path guardrail: {issue}")
        result = self._ack_command("cmd_joints", left_arm=q_send[:7].tolist(),
                                   right_arm=q_send[8:15].tolist(), time_from_start_s=0.0, strict=True)
        self._accepted_cmd16[:7] = result["q14"][:7]
        self._accepted_cmd16[8:15] = result["q14"][7:]
        self._send_grippers_if_needed(float(q_send[7]), float(q_send[15]))

    def _step_track2_locked(self, now: float, q16_meas: np.ndarray) -> tuple[Future | None, str | None]:
        finished_home: Future | None = None
        if self.homing is not None:
            # A late control tick must not skip ahead on a long joint return.
            self._home_sample_t = min(now, self._home_sample_t + CONTROL_DT)
            q_cmd, done = self.homing.sample(self._home_sample_t)
            safe_q, warnings, fault = self.guardrails.filter_joint_command(
                self._prev_cmd16, q_cmd, self.ik_bounds, dt=CONTROL_DT
            )
            if fault:
                detail = f"Track 2 homing guardrail fault: {'; '.join(warnings)}"
                self.watchdog.latch_fault("guardrails", detail, active=False)
                self._fail_jobs_locked(RuntimeError(detail))
                self.homing = None
                return None, detail
            self._prev_cmd16 = safe_q.copy()
            q_send = self._clamp_measured_lead(safe_q, q16_meas)
            self.hold_q16 = q_send
            self._send_track2(q_send, q16_meas, policy=False)
            if done:
                # The last accepted RPC alone does not establish arrival.
                if self._home_finish_t is None:
                    self._home_finish_t = now
                    return None, None
                error = np.abs(self.homing.target - q16_meas)
                if (self._feedback_source_received_s is None
                        or self._feedback_source_received_s <= self._home_finish_t
                        or not np.isfinite(error).all()
                        or np.max(error[MeshClearance.ARM_SLICES]) > math.radians(1)
                        or np.max(error[[7, 15]]) > AT_HOME_EPS):
                    if now - self._home_finish_t > 2.0:
                        raise RuntimeError("Track 2 Home target not reached in measured feedback")
                    return None, None
                self.homing = None
                finished_home = self.home_done
                self.home_done = None
                self.hold_q16 = q16_meas.copy()
            return finished_home, None

        if self.engine is None:
            if not self.pending:
                return None, None
            self._prev_cmd16 = q16_meas.copy()
            self.engine = FOHChunkPlayer(
                CONTROL_DT / self.speed,
                self.ik_bounds,
                self._prev_cmd16,
                now,
                recovery=self.had_started,
                speed=self.speed,
                extrapolate=False,
            )
        e = self.engine
        while self.pending and not e.nq:
            job = self.pending.popleft()
            assert job.knots is not None and job.stationary is not None
            e.enqueue(
                job.identity,
                job.knots,
                max(job.prepared_at, now),
                stationary_arms=np.asarray(job.stationary, dtype=bool),
            )
            self.jobs[job.identity] = job
            if self.batch and job.identity not in self._batch_sent_ids:
                self._batch_sent_ids.add(job.identity)
                dt_step = CONTROL_DT / self.speed
                points = [
                    row[0:7].tolist() + row[8:15].tolist()
                    for row in job.knots
                ]
                times = [float((i + 1) * dt_step) for i in range(len(points))]
                prev = q16_meas
                for row in job.knots:
                    issue = self.guardrails.check_joint_path(self.kin, prev, row)
                    if issue:
                        raise RuntimeError(f"Track 2 batch path guardrail: {issue}")
                    prev = row
                self._ack_command("cmd_joints_batch", points=points, times_from_start_s=times, strict=True)

        before = e.underflows
        try:
            q_cmd = e.sample(now)
        except (ValueError, RuntimeError) as exc:
            detail = f"FOH playback error: {exc}"
            self.watchdog.latch_fault("foh", detail, active=False)
            self._fail_jobs_locked(RuntimeError(detail))
            self.engine = None
            return None, detail
        self.underflows += e.underflows - before
        self.had_started = e.started_once

        safe_q, warnings, fault = self.guardrails.filter_joint_command(
            self._prev_cmd16, q_cmd, self.ik_bounds, dt=CONTROL_DT
        )
        if fault:
            detail = f"Track 2 joint guardrail fault: {'; '.join(warnings)}"
            self.watchdog.latch_fault("guardrails", detail, active=False)
            self._fail_jobs_locked(RuntimeError(detail))
            self.engine = None
            return None, detail
        self._prev_cmd16 = safe_q.copy()
        q_send = self._clamp_measured_lead(safe_q, q16_meas)
        self.hold_q16 = q_send

        if not self.batch:
            self._send_track2(q_send, q16_meas)
        else:
            issue = self.guardrails.check_joint_path(self.kin, q16_meas, q_send)
            if issue:
                raise RuntimeError(f"Track 2 batch playback guardrail: {issue}")
            self._send_grippers_if_needed(float(safe_q[7]), float(safe_q[15]))

        for identity, row, count, _ in e.events:
            job = self.jobs.get(identity)
            if job is None:
                continue
            if row == 0 and not job.started.done():
                job.started.set_result(self._snapshot_locked())
            if row == count:
                self.metrics = self._build_metrics()
                endpoint = job.knots[-1]
                self.metrics["endpoint_arm_error_rad"] = float(
                    np.max(np.abs((endpoint-q16_meas)[np.r_[0:7, 8:15]])))
                self.metrics["endpoint_gripper_measured"] = q16_meas[[7, 15]].tolist()
                self.metrics["endpoint_gripper_requested"] = endpoint[[7, 15]].tolist()
                if not job.done.done():
                    job.done.set_result(dict(self.metrics))
                self.jobs.pop(identity, None)
                self._batch_sent_ids.discard(identity)
        e.events.clear()

        idle = e.active_identity is None and not e.nq and not self.pending
        self.idle_since = (self.idle_since or now) if idle else None
        return None, None

    def _set_wbc_start(self, mounts: np.ndarray) -> None:
        """Start playback and the Cartesian step guard at the same SDK measurement."""
        self._wbc_hold_left = np.asarray(mounts[0], dtype=np.float64).copy()
        self._wbc_hold_right = np.asarray(mounts[1], dtype=np.float64).copy()
        self._wbc_prev_mount_left = self._wbc_hold_left.copy()
        self._wbc_prev_mount_right = self._wbc_hold_right.copy()
        self._wbc_prev_grasp_left, _ = _wbc_grasp_pose(self._wbc_hold_left)
        self._wbc_prev_grasp_right, _ = _wbc_grasp_pose(self._wbc_hold_right)

    def _effective_track1_step_m(self) -> float:
        hpu_safety = self.hpu_info.get("safety") if isinstance(self.hpu_info.get("safety"), dict) else {}
        hpu_step = float((hpu_safety or {}).get("max_tcp_step_m", self.guardrails.config.max_tcp_step_m))
        return min(self.guardrails.config.max_tcp_step_m, hpu_step)

    def _step_track1_locked(self, now: float, wbc_meas: np.ndarray) -> tuple[Future | None, str | None]:
        if self._wbc_player is None:
            if not self.pending:
                return None, None
            self._wbc_player = _Track1PosePlayer(
                CONTROL_DT / self.speed,
                self._wbc_hold_left,
                self._wbc_hold_right,
                self._prev_cmd16[[7, 15]],
                now,
                max_step_m=self._effective_track1_step_m(),
                max_step_rot_rad=TRACK1_MAX_STEP_ROT_RAD,
            )
        p = self._wbc_player
        while self.pending and not p.nq:
            job = self.pending.popleft()
            meta = self._job_meta.pop(job.identity, None)
            assert job.knots is not None and job.stationary is not None
            # For Track 1, job.knots stores (H, 16): [left_xyzw(7), g_l, right_xyzw(7), g_r].
            left_poses = job.knots[:, 0:7]
            right_poses = job.knots[:, 8:15]
            grips = job.knots[:, [7, 15]]
            if not p.homing and meta is not None:
                if meta["anchor_version"] != self._anchor_version or now > meta["expires_at"]:
                    if not job.started.done():
                        job.started.set_result(None)
                    if not job.done.done():
                        job.done.set_result({**self.metrics, "skipped": "expired Track 1 chunk"})
                    if not self.pending and p.active_identity is None and not p.nq:
                        self._wbc_prev_mount_left = p._left_pos.copy()
                        self._wbc_prev_mount_right = p._right_pos.copy()
                        self._wbc_prev_grasp_left, _ = _wbc_grasp_pose(p._left_pos)
                        self._wbc_prev_grasp_right, _ = _wbc_grasp_pose(p._right_pos)
                    continue
                ref_l = p._active.left_poses[-1] if p._active is not None else p._left_pos
                ref_r = p._active.right_poses[-1] if p._active is not None else p._right_pos
                target_l = ref_l if bool(job.stationary[0]) else left_poses[0]
                target_r = ref_r if bool(job.stationary[1]) else right_poses[0]
                for side, p0, p1 in (("left", ref_l, target_l), ("right", ref_r, target_r)):
                    d_m = float(np.linalg.norm(p1[:3] - p0[:3]))
                    g0, _ = _wbc_grasp_pose(p0)
                    g1, _ = _wbc_grasp_pose(p1)
                    d_g = float(np.linalg.norm(g1 - g0))
                    d_r = _quat_angle_xyzw(p0[3:7], p1[3:7])
                    if (
                        d_m > TRACK1_CHUNK_ENTRY_MAX_STEP_M + 1e-9
                        or d_g > TRACK1_CHUNK_ENTRY_MAX_STEP_M + 1e-9
                        or d_r > TRACK1_CHUNK_ENTRY_MAX_ROT_RAD + 1e-9
                    ):
                        raise RuntimeError(
                            f"Track 1 runtime entry step exceeded limit ({side}: "
                            f"mount={d_m * 1000:.1f}mm, grasp={d_g * 1000:.1f}mm, rot={math.degrees(d_r):.1f}deg)"
                        )
            p.enqueue(
                job.identity,
                left_poses,
                right_poses,
                grips,
                stationary_arms=(bool(job.stationary[0]), bool(job.stationary[1])),
            )
            self.jobs[job.identity] = job

        left_xyzw, right_xyzw, grips = p.sample(now)
        cfg = self.guardrails.config
        hpu = self.hpu_info.get("safety") or {}
        # Actual tick times differ from the planning grid. Project only active
        # command samples, never feedback, a locked arm, idle holds or Home.
        if p._active is not None and not (p.homing or cfg.strict_z_floor or hpu.get("strict_z_floor")):
            _, floor, finger_floor = _track1_z_limits(cfg, hpu)
            for arm, mount in enumerate((left_xyzw, right_xyzw)):
                if not p._active.arms[arm]:
                    _clamp_track1_z(mount, self._finger_envelopes[arm], floor, finger_floor)
        for source, mounts in (("feedback", wbc_meas), ("command", (left_xyzw, right_xyzw))):
            errors = _check_track1_pose_safety(*mounts, cfg, hpu, finger_envelopes=self._finger_envelopes)
            if errors:
                raise RuntimeError(f"Track 1 {source} rejected: {', '.join(errors)}")
        self._wbc_hold_left = left_xyzw.copy()
        self._wbc_hold_right = right_xyzw.copy()
        self._prev_cmd16[7] = float(grips[0])
        self._prev_cmd16[15] = float(grips[1])

        reply = self._ack_command(
            "cmd_ee_wbc",
            left_pose_xyzw=left_xyzw.tolist(),
            right_pose_xyzw=right_xyzw.tolist(),
            ee_frames=list(self.cfg.track1_wbc.ee_frames),
            reference_frames=list(self.cfg.track1_wbc.reference_frames),
        )
        if p.homing and reply.get("warnings"):
            raise RuntimeError(f"Track 1 Home adjusted by HPU: {reply['warnings']}")
        self._send_grippers_if_needed(float(grips[0]), float(grips[1]))

        for identity, row, count, _ in p.events:
            job = self.jobs.get(identity)
            if job is None:
                continue
            if row == 0 and not job.started.done():
                job.started.set_result(self._snapshot_locked())
            if row == count:
                self.metrics = self._build_metrics()
                if not job.done.done():
                    job.done.set_result(dict(self.metrics))
                self.jobs.pop(identity, None)
        p.events.clear()

        idle = p.active_identity is None and not p.nq and not self.pending
        self.idle_since = (self.idle_since or now) if idle else None
        return None, None

    # StationAdapter & streaming surface ----------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        catalog = [
            {
                "suite": "G1 Tabletop",
                "tasks": [
                    {"name": name, "prompt": prompt, "ready": True}
                    for name, prompt in TASKS.items()
                ],
            }
        ]
        out: dict[str, Any] = {
            "task": self.task,
            "prompt": self.prompt,
            "seed": self.seed,
            "gripper": "linear",
            "shapes": [self.top_shape, self.wrist_shape, self.wrist_shape],
            "camera_profile": self.camera_profile,
            "camera_pipeline": {"preset": self.camera_profile, "cameras": [
                {"render": list(shape[:2]), "crop": None, "zoom": 1.0}
                for shape in (self.top_shape, self.wrist_shape, self.wrist_shape)]},
            "g1_calibration": {
                "head_K_rectified": self.camera_pipeline.top.K_new.tolist(),
                "head_R_rectification": self.camera_pipeline.top.R_rect.tolist(),
                "head_coverage": self.camera_pipeline.top.coverage(),
                "sensor_calibration": self.sensor_calibration,

                "leg_q": self.kin.leg_q.tolist(), "head_q": self.kin.head_q.tolist(),
                "delta_t": self.kin.delta_t.tolist(), "warnings": list(self.calibration_warnings),
                "guardrails": asdict(self.guardrails.config),
                "max_playback_speed": self.max_playback_speed,
                "z_table_g1": self.cfg.z_table_g1,
                "z_table_sdk_m": self.cfg.track1_wbc.z_table_sdk_m,
                "track1_z_tracking_margin_m": TRACK1_Z_TRACKING_MARGIN_M if self.track == "track1" else None,
            },
            "state_dim": 20,
            "preset": self.preset_name,
            "presets": {"real": {**PRESETS["real"], "playback_speed": min(0.25, self.max_playback_speed)}},
            "sim_clock": "realtime",
            "sim_clocks": ["realtime"],
            "catalog": catalog,
            "arms": [
                {
                    "id": "galbot_g1",
                    "label": "Galbot G1",
                    "detail": f"Galbot G1 real bimanual ({self.track}, {'readonly' if self.readonly else 'live'})",
                }
            ],
            "home": "home pose",
            "hardware_lease": True,
            "hardware_status": self.hardware(),
            "fault": self.fault_state(),
            "readonly": bool(self.readonly),
            "track": self.track,
            "wbc_ready": bool(self.wbc_ready),
            "calibration_warnings": list(self.calibration_warnings),
        }
        if self.view is not None:
            out["view"] = self.view.describe()
        if self.viser is not None:
            out["view_port"] = int(self.viser.port)
        return out

    def joints(self) -> np.ndarray:
        with self.lock:
            return q16_to_q14(self._q16_meas)

    def views(self) -> list[np.ndarray]:
        with self.lock:
            frame = self._latest_frame
        images, _, _ = self._process_frame(frame)
        return images

    def frames(self) -> list[np.ndarray]:
        return self.views()

    def _observe(
        self,
        snap: dict[str, Any] | None,
        jpeg_fn: Callable[[np.ndarray], bytes] | None = None,
    ) -> dict[str, Any]:
        if snap is None:
            with self.lock:
                snap = self._snapshot_locked()
        frame = snap["frame"]
        # The pipeline may already be streaming newer feedback when this image
        # is encoded. Each relative action chunk belongs to its capture packet.
        mounts = None
        if self.track == "track1":
            try:
                mounts = wbc_mount_poses(frame)
            except (ValueError, TypeError):
                with self.lock:
                    self._clear_anchor_locked()
                raise
        images, q16, t_copy = self._process_frame(frame)
        if mounts is not None:
            p_l, r_l = _wbc_grasp_pose(mounts[0])
            p_r, r_r = _wbc_grasp_pose(mounts[1])
            state = encode_state20(p_l, r_l, q16[7], p_r, r_r, q16[15], delta_t=self.delta_t)
        else:
            state = np.asarray(self.kin.encode_q16(q16), dtype=np.float32)
        q14 = q16_to_q14(q16)
        jpegs = [jpeg_fn(im) for im in images] if jpeg_fn is not None else None
        with self.lock:
            if not self.watchdog.held and snap.get("fault_version") == self.watchdog.fault_version:
                if mounts is not None and self._wbc_player is None and not self.pending:
                    self._set_wbc_start(mounts)
                self.anchor20 = state.astype(np.float64)
                self._anchor_ts = float(frame.get("recv_ts", time.monotonic()))
                self._anchor_mounts = mounts.copy() if mounts is not None else None
                self._anchor_source_job = snap.get("capture_job")
        out: dict[str, Any] = {
            "images": images,
            "state": state,
            "q": q14,
            "metrics": {**snap["metrics"], "capture_q16": q16.tolist(),
                        "capture_feedback_ts": snap["frame"].get("feedback_ts"),
                        "capture_frame_ts": snap["frame"].get("frame_ts")},
            "prompt": self.prompt,
            "t_copy": t_copy,
        }
        if mounts is not None:
            out["metrics"]["capture_wbc_mount_xyzw"] = mounts.tolist()
        if jpegs is not None:
            out["jpegs"] = jpegs
        return out

    def capture(self, snapshot=None, jpeg=None) -> dict[str, Any]:
        if snapshot is None and self._phase is not None:
            snapshot, self._phase = self._phase, None
        return self._observe(snapshot, jpeg)

    def capture_started(self, job: Job, jpeg_fn: Callable[[np.ndarray], bytes]) -> Future:
        out: Future = Future()

        def _done(f: Future) -> None:
            if out.done():
                return
            exc = f.exception()
            if exc is not None:
                out.set_exception(exc)
            else:
                out.set_result(f.result())

        def _on_start(f: Future) -> None:
            if out.done():
                return
            exc = f.exception()
            if exc is not None:
                out.set_exception(exc)
                return
            snap = f.result()
            if snap is None:
                out.set_result(None)
                return
            try:
                self.post.submit(self._observe, {**snap, "capture_job": job.identity}, jpeg_fn).add_done_callback(_done)
            except RuntimeError as exc2:
                out.set_exception(exc2)

        job.started.add_done_callback(_on_start)
        return out

    def _latch_submit_fault(self, detail: str) -> None:
        print(f"[guardrails] latch_submit_fault: {detail}", flush=True)
        self.watchdog.latch_fault("guardrails", detail, active=False)
        with self.lock:
            self._fail_jobs_locked(RuntimeError(detail))
            self.engine = None
            self._wbc_player = None
            self.tail = None
            self.prev = None
            self._clear_anchor_locked()
        self._send_hpu_hold(detail)

    def _check_track1_goals(
        self,
        actions_arr: np.ndarray,
        anchor: np.ndarray,
        start_mount_l: np.ndarray,
        start_mount_r: np.ndarray,
        *,
        speed_f: float,
        stationary: np.ndarray | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> tuple[
        list[tuple[tuple[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray, float]]],
        np.ndarray,
        np.ndarray,
        list[str],
        bool,
        list[str],
        int,
    ]:
        """Clamp active targets like the bridge, then check the path that will be played."""
        cfg = self.guardrails.config
        hpu_safety = self.hpu_info.get("safety") or {}
        table, floor, finger_floor = _track1_z_limits(cfg, hpu_safety)
        strict = cfg.strict_z_floor or hpu_safety.get("strict_z_floor", False)
        diagnostics = {} if diagnostics is None else diagnostics
        diagnostics.update(
            track="track1", anchor20=anchor.tolist(), start_mounts_xyzw=[start_mount_l.tolist(), start_mount_r.tolist()],
            speed=speed_f, table_z_m=table, z_floor_m=floor, strict_z_floor=strict,
            z_tracking_margin_m=0.0 if strict else TRACK1_Z_TRACKING_MARGIN_M,
            min_finger_gap_m=cfg.track1_finger_clearance_m, finger_sample_pad_m=TRACK1_FINGER_SAMPLE_PAD_M,
        )
        goals = decode_action_chunk(actions_arr, anchor, delta_t=self.kin.delta_t)
        actions_safe = actions_arr.astype(np.float64, copy=True)
        packed = np.empty((len(goals), 16), dtype=np.float64)
        corrections = []
        warnings: list[str] = []
        reasons: list[str] = []
        exec_step_m = self._effective_track1_step_m()

        prev_l = np.asarray(start_mount_l, dtype=np.float64).copy()
        prev_r = np.asarray(start_mount_r, dtype=np.float64).copy()
        failure = {}
        start_errs = _check_track1_pose_safety(prev_l, prev_r, self.guardrails.config, hpu_safety,
                                               finger_envelopes=self._finger_envelopes, failure=failure)
        if start_errs:
            diagnostics["failure"] = {"start": True, "phase": "start", "errors": start_errs, **failure}
            return goals, packed, actions_safe, list(start_errs), True, [f"start:{e}" for e in start_errs], 0

        total_steps = 0
        raw_prev = (prev_l, prev_r)
        previous_lifts = set()
        for row_idx, ((p_l, r_l, g_l), (p_r, r_r, g_r)) in enumerate(goals):
            if not (np.all(np.isfinite(p_l)) and np.all(np.isfinite(r_l)) and np.all(np.isfinite(p_r)) and np.all(np.isfinite(r_r))):
                reasons.append(f"row={row_idx}:nonfinite_tcp_target")
                return goals, packed, actions_safe, reasons, True, reasons, total_steps

            cur_l = prev_l.copy() if (stationary is not None and bool(stationary[0])) else pose_to_mount_xyzw(p_l, r_l)
            cur_r = prev_r.copy() if (stationary is not None and bool(stationary[1])) else pose_to_mount_xyzw(p_r, r_r)
            cur_l[3:7] = _align_quat_sign(prev_l[3:7], cur_l[3:7])
            cur_r[3:7] = _align_quat_sign(prev_r[3:7], cur_r[3:7])

            raw_cur = (cur_l.copy(), cur_r.copy())
            lifts = set()
            for arm, (side, p0, p1) in enumerate((("left", prev_l, cur_l), ("right", prev_r, cur_r))):
                if not strict and (stationary is None or not stationary[arm]):
                    dz = _clamp_track1_z(p1, self._finger_envelopes[arm], floor, finger_floor)
                    if dz:
                        lifts.add(arm)
                        corrections.append({"row": row_idx, "side": side, "dz_m": dz})
                        goals[row_idx][arm][0][2] += dz
                        actions_safe[row_idx, 10 * arm + 2] += dz
                # Compare like with like. Consecutive clamped targets must neither
                # hide an oversized raw step nor create one against the raw path.
                d_mount = d_grasp = 0.0
                for m0, m1 in ((raw_prev[arm], raw_cur[arm]), (p0, p1)):
                    d_mount = max(d_mount, float(np.linalg.norm(m1[:3] - m0[:3])))
                    g0, _ = _wbc_grasp_pose(m0)
                    g1, _ = _wbc_grasp_pose(m1)
                    d_grasp = max(d_grasp, float(np.linalg.norm(g1 - g0)))
                d_rot = _quat_angle_xyzw(p0[3:7], p1[3:7])
                if row_idx == 0:
                    if d_grasp > TRACK1_CHUNK_ENTRY_MAX_STEP_M + 1e-9:
                        reasons.append(
                            f"{side}:tcp_step_fault(entry_grasp={d_grasp * 1000:.1f}mm>{TRACK1_CHUNK_ENTRY_MAX_STEP_M * 1000:.1f}mm)"
                        )
                    if d_mount > TRACK1_CHUNK_ENTRY_MAX_STEP_M + 1e-9:
                        reasons.append(
                            f"{side}:tcp_step_fault(entry_mount={d_mount * 1000:.1f}mm>{TRACK1_CHUNK_ENTRY_MAX_STEP_M * 1000:.1f}mm)"
                        )
                    if d_rot > TRACK1_CHUNK_ENTRY_MAX_ROT_RAD + 1e-9:
                        reasons.append(
                            f"{side}:rot_step_fault(entry_rot={math.degrees(d_rot):.1f}deg>{math.degrees(TRACK1_CHUNK_ENTRY_MAX_ROT_RAD):.1f}deg)"
                        )
                else:
                    intra_grasp_lim = max(self.guardrails.config.max_tcp_step_m, TRACK1_INTRA_MAX_STEP_M)
                    intra_mount_lim = max(self.guardrails.config.max_tcp_step_m, TRACK1_INTRA_MAX_STEP_M)
                    if d_grasp > intra_grasp_lim + 1e-9:
                        reasons.append(
                            f"{side}:intra_tcp_step_fault(grasp={d_grasp * 1000:.1f}mm>{intra_grasp_lim * 1000:.1f}mm)"
                        )
                    if d_mount > intra_mount_lim + 1e-9:
                        reasons.append(
                            f"{side}:intra_tcp_step_fault(mount={d_mount * 1000:.1f}mm>{intra_mount_lim * 1000:.1f}mm)"
                        )
                    if d_rot > TRACK1_INTRA_MAX_ROT_RAD + 1e-9:
                        reasons.append(
                            f"{side}:intra_rot_step_fault(rot={math.degrees(d_rot):.1f}deg>{math.degrees(TRACK1_INTRA_MAX_ROT_RAD):.1f}deg)"
                        )
            if reasons:
                return goals, packed, actions_safe, list(reasons), True, reasons, total_steps

            steps = _track1_segment_steps(
                prev_l,
                cur_l,
                prev_r,
                cur_r,
                max_step_m=exec_step_m,
                max_step_rot_rad=TRACK1_MAX_STEP_ROT_RAD,
            )
            total_steps += steps
            n_samples = max(steps, math.ceil(steps / max(speed_f, MIN_PLAYBACK_SPEED)), 4)
            sub_prev_l, sub_prev_r = prev_l, prev_r
            pg_prev_l, _ = _wbc_grasp_pose(prev_l)
            pg_prev_r, _ = _wbc_grasp_pose(prev_r)
            for k in range(1, n_samples + 1):
                u = k / n_samples
                ml_u = _interp_pose_xyzw(prev_l, cur_l, u)
                mr_u = _interp_pose_xyzw(prev_r, cur_r, u)
                # Linear mount interpolation plus SLERP can dip between two
                # projected knots. Leave independent arc violations as errors.
                if not strict:
                    for arm, mount in enumerate((ml_u, mr_u)):
                        if stationary is None or not stationary[arm]:
                            _clamp_track1_z(mount, self._finger_envelopes[arm], floor, finger_floor,
                                            allow_floor_lift=arm in lifts or arm in previous_lifts)
                pose_errs = _check_track1_pose_safety(ml_u, mr_u, cfg, hpu_safety,
                                                      finger_envelopes=self._finger_envelopes, failure=failure)
                if pose_errs:
                    diagnostics["failure"] = {
                        "row": row_idx, "u": u, "errors": pose_errs,
                        "phase": "clamped" if lifts or previous_lifts else "raw",
                        "target_min_z_m": [float(min(m[2], _wbc_grasp_pose(m)[0][2])) for m in (cur_l, cur_r)],
                        **failure,
                    }
                    rej = [f"row={row_idx} u={u:.2f}:{e}" for e in pose_errs]
                    return goals, packed, actions_safe, list(rej), True, rej, total_steps
                pg_l_u, _ = _wbc_grasp_pose(ml_u)
                pg_r_u, _ = _wbc_grasp_pose(mr_u)
                sub_step = max(
                    float(np.linalg.norm(ml_u[:3] - sub_prev_l[:3])),
                    float(np.linalg.norm(mr_u[:3] - sub_prev_r[:3])),
                    float(np.linalg.norm(pg_l_u - pg_prev_l)),
                    float(np.linalg.norm(pg_r_u - pg_prev_r)),
                )
                if sub_step > exec_step_m + 1e-5:
                    rej = [f"row={row_idx} u={u:.2f}:substep_exceeded({sub_step * 1000:.2f}mm>{exec_step_m * 1000:.2f}mm)"]
                    return goals, packed, actions_safe, list(rej), True, rej, total_steps
                sub_prev_l, sub_prev_r = ml_u, mr_u
                pg_prev_l, pg_prev_r = pg_l_u, pg_r_u

            packed[row_idx, 0:7] = cur_l
            packed[row_idx, 7] = float(np.clip(g_l, 0.0, 1.0))
            packed[row_idx, 8:15] = cur_r
            packed[row_idx, 15] = float(np.clip(g_r, 0.0, 1.0))
            prev_l, prev_r = cur_l, cur_r
            previous_lifts = lifts
            raw_prev = raw_cur

        if corrections:
            diagnostics["z_corrections"] = corrections
            warnings.append("z_floor_clamp")
        return goals, packed, actions_safe, warnings, False, reasons, total_steps

    def _check_cartesian_goals(
        self,
        actions_arr: np.ndarray,
        anchor: np.ndarray,
        p_l_prev: np.ndarray,
        p_r_prev: np.ndarray,
    ) -> tuple[
        list[tuple[tuple[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray, float]]],
        np.ndarray,
        list[str],
        bool,
        list[str],
    ]:
        goals = decode_action_chunk(actions_arr, anchor, delta_t=self.kin.delta_t)
        actions_safe = actions_arr.copy()
        safe_goals = []
        warnings: list[str] = []
        reasons: list[str] = []
        fault_tripped = False
        for row_idx, ((p_l, r_l, g_l), (p_r, r_r, g_r)) in enumerate(goals):
            outcome = self.guardrails.check_tcp_targets(p_l, p_r, p_l_prev, p_r_prev)
            if outcome.warnings:
                warnings.extend(outcome.warnings)
            if not outcome.accepted or outcome.fault_tripped:
                dl = float(np.linalg.norm(p_l - p_l_prev))
                dr = float(np.linalg.norm(p_r - p_r_prev))
                print(
                    f"[guardrails] tcp reject row={row_idx} reasons={outcome.reasons} "
                    f"p_l={np.round(p_l, 4).tolist()} dL={dl:.4f}m "
                    f"p_r={np.round(p_r, 4).tolist()} dR={dr:.4f}m",
                    flush=True,
                )
                fault_tripped = True
                reasons.extend(outcome.reasons or ["tcp_guardrail_rejected"])
                safe_goals.append(((outcome.p_left, r_l, g_l), (outcome.p_right, r_r, g_r)))
                break
            if self.track == "track2":
                floor = self.guardrails.config.z_floor + .005
                outcome.p_left[2] = max(outcome.p_left[2], floor)
                outcome.p_right[2] = max(outcome.p_right[2], floor)
            if outcome.warnings or self.track == "track2":
                actions_safe[row_idx, 0:3] = (outcome.p_left + self.kin.delta_t) - anchor[0:3]
                actions_safe[row_idx, 10:13] = (outcome.p_right + self.kin.delta_t) - anchor[10:13]
            safe_goals.append(((outcome.p_left, r_l, g_l), (outcome.p_right, r_r, g_r)))
            p_l_prev = outcome.p_left
            p_r_prev = outcome.p_right
        return safe_goals, actions_safe, warnings, fault_tripped, reasons

    def _plan_track2(self, actions_arr, anchor, seed, previous, speed_f):
        """Solve and verify the actual joint knots prior to queuing a Track 2 chunk."""
        t0 = time.monotonic()
        (p_l_prev, _), (p_r_prev, _) = self.kin.tcp_poses(seed)
        safe_goals, actions_safe, warnings, fault_tripped, reasons = self._check_cartesian_goals(
            actions_arr, anchor, p_l_prev, p_r_prev)
        if fault_tripped:
            raise RuntimeError(f"Track 2 Cartesian guardrail rejected chunk: {reasons}")
        safe_seed = np.clip(seed, self.ik_bounds[:, 0], self.ik_bounds[:, 1])
        knots, stationary, metrics = self.kin.plan(
            actions_safe, anchor, safe_seed, previous, position_priority=True)
        if not metrics["converged"]:
            raise RuntimeError(f"Track 2 IK guardrail: unconverged ({metrics['max_pos_err_m']*1000:.1f} mm, "
                               f"{math.degrees(metrics['max_rot_err_rad']):.1f} deg)")
        safe_knots = np.empty_like(knots)
        q_prev = safe_seed
        elbow_min_z = float("inf")
        for i, row in enumerate(knots):
            safe_q, joint_warnings, fault = self.guardrails.filter_joint_command(
                q_prev, row, self.ik_bounds, dt=CONTROL_DT / speed_f)
            if fault:
                raise RuntimeError(f"Joint guardrail fault: {joint_warnings}")
            warnings.extend(joint_warnings)
            elbow_min_z = min(elbow_min_z, *(p[2] for p in self.kin.elbow_positions(safe_q)))
            safe_knots[i] = safe_q
            q_prev = safe_q
        issue = self.guardrails.check_ik_knots(self.kin, safe_seed, safe_knots, safe_goals)
        if issue:
            raise RuntimeError(f"Track 2 planned path guardrail: {issue}")
        if len(safe_knots) == 1:
            safe_knots = np.repeat(safe_knots, 2, axis=0)
        metrics.update(plan_ms=(time.monotonic()-t0)*1000, warnings=warnings,
                       elbow_min_z_m=float(elbow_min_z),
                       elbow_clearance_ok=bool(elbow_min_z >= self.guardrails.config.elbow_z_floor))
        return safe_knots, stationary, metrics, actions_safe

    def _playback_speed(self, speed: float) -> float:
        speed_f = float(speed)
        if not np.isfinite(speed_f) or not (MIN_PLAYBACK_SPEED <= speed_f <= 1.0):
            raise ValueError(f"Playback speed must be between {MIN_PLAYBACK_SPEED} and 1.0, got {speed}")
        if speed_f > self.max_playback_speed + 1e-6 and not self._speed_cap_warned:
            print(
                f"[speed] UI requested {speed_f:.2f}x, capped to --max-speed-scale={self.max_playback_speed:.2f}x",
                flush=True,
            )
            self._speed_cap_warned = True
        return min(speed_f, self.max_playback_speed)

    def submit(self, actions, speed: float = 1.0, lookahead: bool = True) -> Job:
        del lookahead
        if self.watchdog.held:
            detail = "; ".join(f"{f['device']}: {f['detail']}" for f in self.fault_state()["faults"])
            raise RuntimeError(f"Station held ({detail}): Resume or Home")
        if not self.readonly:
            self._release_intentional_hpu_hold()
        speed_f = self._playback_speed(speed)

        actions_arr = np.asarray(actions, dtype=np.float64).reshape(-1, 20)
        if actions_arr.shape[0] < 1 or not np.all(np.isfinite(actions_arr)):
            raise ValueError(f"actions must be finite with shape (H, 20) and H >= 1, got {actions_arr.shape}")

        with self.lock:
            if self.anchor20 is None:
                job = Job(0.0, None, None, skipped=True)
                job.started.set_result(None)
                job.done.set_result({**self.metrics, "skipped": "chunk planned before capture / reset"})
                return job

            now = time.monotonic()
            measured = self._q16_meas.copy()
            anchor = self.anchor20.copy()
            anchor_ts = self._anchor_ts
            anchor_mounts = None if self._anchor_mounts is None else self._anchor_mounts.copy()
            anchor_source = self._anchor_source_job
            plan_anchor_version = self._anchor_version
            plan_fault_version = self.watchdog.fault_version
            snap = self._snapshot_locked()
            rest = (
                self.engine is None
                and self._wbc_player is None
                or (self.idle_since is not None and now - self.idle_since > IDLE_FROM_REST_S)
            )
            seed = measured if self.tail is None else self.tail.copy()
            previous = None if rest or self.prev is None else self.prev.copy()
            if self.track == "track1":
                p_l_prev_wbc = self._wbc_prev_grasp_left.copy()
                p_r_prev_wbc = self._wbc_prev_grasp_right.copy()
                m_l_prev_wbc = self._wbc_prev_mount_left.copy()
                m_r_prev_wbc = self._wbc_prev_mount_right.copy()
                last_hold = np.stack((self._wbc_hold_left, self._wbc_hold_right))
                wbc_idle = (
                    self._wbc_player is None
                    or (self._wbc_player.active_identity is None and not self._wbc_player.nq)
                ) and not self.pending

        # Mode A: readonly Phase 3a dry-run (ZERO write RPCs to HPU).
        if self.readonly:
            diagnostics = {}
            if self.track == "track1":
                stationary = stationary_arm_mask_variable(actions_arr)
                safe_goals, _, actions_safe, warnings, fault_tripped, reasons, _ = self._check_track1_goals(
                    actions_arr, anchor, m_l_prev_wbc, m_r_prev_wbc, speed_f=speed_f, stationary=stationary,
                    diagnostics=diagnostics,
                )
                p_l_seed, p_r_seed = p_l_prev_wbc, p_r_prev_wbc
            else:
                (p_l_seed, _), (p_r_seed, _) = self.kin.tcp_poses(measured)
                safe_goals, actions_safe, warnings, fault_tripped, reasons = self._check_cartesian_goals(
                    actions_arr, anchor, p_l_seed, p_r_seed
                )
            if fault_tripped:
                all_warnings = warnings + [f"rejected:{r}" for r in reasons]
                self.last_dry_run = {
                    "readonly": True,
                    "track": self.track,
                    "horizon": int(actions_arr.shape[0]),
                    "accepted": False,
                    "guardrail_warnings": all_warnings,
                    "reasons": reasons,
                }
                detail = f"Cartesian guardrail rejected dry-run chunk: {'; '.join(reasons)}"
                if self.track == "track1":
                    raise Track1GuardrailError(detail, diagnostics)
                raise RuntimeError(detail)

            safe_seed = np.clip(measured, self.ik_bounds[:, 0], self.ik_bounds[:, 1])
            ik_delta_left, ik_delta_right = [], []
            if self.track == "track2":
                try:
                    knots, stationary, ik_metrics, actions_safe = self._plan_track2(
                        actions_arr, anchor, safe_seed, None, speed_f)
                except RuntimeError as exc:
                    self.last_dry_run = {"readonly": True, "track": self.track, "accepted": False,
                                         "reasons": [str(exc)]}
                    raise
                ik_delta_left = (knots[-1, 0:7] - safe_seed[0:7]).tolist()
                ik_delta_right = (knots[-1, 8:15] - safe_seed[8:15]).tolist()
                elbow_samples = knots
                final_grips = knots[-1, [7, 15]]
            else:
                # The SDK chooses the arm configuration. Only measured elbows
                # are available for a read-only Track 1 check.
                stationary = stationary_arm_mask_variable(actions_arr)
                ik_metrics = {}
                elbow_samples = measured[None, :]
                final_grips = [goal[2] for goal in safe_goals[-1]]
            wbc_left = [pose_to_mount_xyzw(p_l, r_l).tolist() for (p_l, r_l, _), _ in safe_goals]
            wbc_right = [pose_to_mount_xyzw(p_r, r_r).tolist() for _, (p_r, r_r, _) in safe_goals]
            (p_l_last, _, _), (p_r_last, _, _) = safe_goals[-1]

            elbow_min_z = float("inf")
            elbow_clearance_ok = True
            for sample in elbow_samples:
                p_el_l, p_el_r = self.kin.elbow_positions(sample)
                elbow_min_z = min(elbow_min_z, float(p_el_l[2]), float(p_el_r[2]))
                el_ok, el_warn = self.guardrails.check_elbow_clearance(p_el_l, p_el_r)
                if not el_ok:
                    elbow_clearance_ok = False
                    warnings.extend(el_warn)

            self.last_dry_run = {
                "readonly": True,
                "track": self.track,
                "horizon": int(actions_arr.shape[0]),
                "accepted": True,
                "delta_p_left": (p_l_last - p_l_seed).tolist(),
                "delta_p_right": (p_r_last - p_r_seed).tolist(),
                "ik_delta_q_left": ik_delta_left,
                "ik_delta_q_right": ik_delta_right,
                "wbc_mount_left_xyzw": wbc_left,
                "wbc_mount_right_xyzw": wbc_right,
                "wbc_mount_left_last_xyzw": wbc_left[-1],
                "wbc_mount_right_last_xyzw": wbc_right[-1],
                "gripper_left_sdk_m": ora_grip_to_sdk_width(final_grips[0]),
                "gripper_right_sdk_m": ora_grip_to_sdk_width(final_grips[1]),
                "guardrail_warnings": warnings,
                "ik_metrics": ik_metrics,
                "stationary": stationary.tolist(),
                "elbow_min_z_m": float(elbow_min_z),
                "elbow_check": "measured" if self.track == "track1" else "planned",
                "elbow_clearance_ok": bool(elbow_clearance_ok),
            }
            self.timing = {"readonly_dry_run": True, **ik_metrics}

            if self.chunk_shown:
                if self.view is not None:
                    self.view.predictions(actions_safe, anchor, self.kin.delta_t)
                if self.viser is not None:
                    self.viser.predictions(actions_safe, anchor, self.kin.delta_t)

            identity = max(time.monotonic(), self.last_identity + 1e-6)
            self.last_identity = identity
            job = Job(identity, None, stationary)
            job.plan_diagnostics = diagnostics
            job.started.set_result(snap)
            job.done.set_result({**self.metrics, "readonly_dry_run": True, "last_dry_run": self.last_dry_run})
            return job

        # Mode C: live Track 1 WBC xyzw mount pose streaming.
        if self.track == "track1":
            t0 = time.monotonic()
            state = self.client.latest_state()
            if (
                not self.client.connected
                or not state
                or state.get("feedback_ts") is None
                or (t0 - float(state.get("recv_ts", 0.0))) > self.guardrails.config.stale_feedback_s
            ):
                detail = "Track 1 submit requires fresh SDK feedback"
                self._latch_submit_fault(detail)
                raise RuntimeError(detail)

            if anchor_ts is not None and (t0 - anchor_ts) > self.track1_max_anchor_age_s:
                age = t0 - anchor_ts
                skip_msg = f"expired Track 1 anchor ({age:.2f}s > {self.track1_max_anchor_age_s:.2f}s)"
                print(f"[g1-real][track1] skipped chunk: {skip_msg}", flush=True)
                with self.lock:
                    if self._anchor_version == plan_anchor_version:
                        self._clear_anchor_locked()
                job = Job(0.0, None, None, skipped=True)
                job.started.set_result(None)
                job.done.set_result({**self.metrics, "skipped": skip_msg})
                return job

            if wbc_idle:
                live_mounts = wbc_mount_poses(state)
                if anchor_mounts is not None:
                    drift_m, drift_rad = wbc_pose_error(live_mounts, anchor_mounts)
                    if drift_m > TRACK1_ANCHOR_DRIFT_POS_M or drift_rad > TRACK1_ANCHOR_DRIFT_ROT_RAD:
                        residual_m, residual_rad = wbc_pose_error(live_mounts, last_hold)
                        drift = {
                            "source": "chunk_start" if anchor_source is not None else "capture",
                            "source_job": anchor_source,
                            "age_s": None if anchor_ts is None else t0 - anchor_ts,
                            "anchor_mounts_xyzw": anchor_mounts.tolist(),
                            "live_mounts_xyzw": live_mounts.tolist(),
                            "hold_mounts_xyzw": last_hold.tolist(),
                            "drift_mm": drift_m * 1000, "drift_deg": math.degrees(drift_rad),
                            "hold_error_mm": residual_m * 1000, "hold_error_deg": math.degrees(residual_rad),
                        }
                        skip_msg = (
                            f"stale Track 1 anchor: robot moved since capture "
                            f"({drift_m * 1000:.1f}mm, {math.degrees(drift_rad):.1f}deg)"
                        )
                        print(f"[g1-real][track1] skipped chunk: {skip_msg} source={drift['source']} "
                              f"job={anchor_source} age_s={drift['age_s']} hold_error="
                              f"{drift['hold_error_mm']:.1f}mm/{drift['hold_error_deg']:.1f}deg", flush=True)
                        with self.lock:
                            if self._anchor_version == plan_anchor_version:
                                self._clear_anchor_locked()
                        job = Job(0.0, None, None, skipped=True)
                        job.started.set_result(None)
                        job.done.set_result({**self.metrics, "skipped": skip_msg, "anchor_diagnostics": drift})
                        return job
                start_l, start_r = live_mounts[0].copy(), live_mounts[1].copy()
            else:
                start_l, start_r = m_l_prev_wbc, m_r_prev_wbc

            h_in = int(actions_arr.shape[0])
            stationary = stationary_arm_mask(actions_arr) if h_in == 5 else stationary_arm_mask_variable(actions_arr)
            diagnostics = {"source_job": anchor_source, "idle": wbc_idle,
                           "anchor_age_s": None if anchor_ts is None else t0 - anchor_ts}
            safe_goals, packed, actions_safe, warnings, fault_tripped, reasons, total_steps = self._check_track1_goals(
                actions_arr, anchor, start_l, start_r, speed_f=speed_f, stationary=stationary,
                diagnostics=diagnostics,
            )
            if fault_tripped:
                detail = f"Track 1 Cartesian guardrail rejected chunk: {'; '.join(reasons)}"
                error = Track1GuardrailError(detail, diagnostics)
                self._latch_submit_fault(str(error))
                raise error

            self.timing = {"plan_ms": (time.monotonic() - t0) * 1e3, "track": "track1", "warnings": warnings}

            with self.lock:
                if (
                    self.watchdog.held
                    or self.watchdog.fault_version != plan_fault_version
                    or self._anchor_version != plan_anchor_version
                    or self.anchor20 is None
                ):
                    job = Job(0.0, None, None, skipped=True)
                    job.started.set_result(None)
                    job.done.set_result({**self.metrics, "skipped": "chunk cancelled by reset"})
                    return job
                now_idle = (
                    self._wbc_player is None
                    or (self._wbc_player.active_identity is None and not self._wbc_player.nq)
                ) and not self.pending
                if now_idle:
                    self._set_wbc_start(np.stack([start_l, start_r], axis=0))
                    self._wbc_player = None
                self.lease = True
                self.gravity_mode = False
                if (
                    self._wbc_player is not None
                    and (speed_f != self.speed or self._wbc_player.homing)
                    and self._wbc_player.active_identity is None
                    and not self._wbc_player.nq
                ):
                    self._wbc_player = None
                if self._wbc_player is None:
                    self.speed = speed_f

                identity = max(time.monotonic(), self.last_identity + 1e-6)
                self.last_identity = identity
                job = Job(identity, packed, stationary)
                job.plan_diagnostics = diagnostics
                job.prepared_at = time.monotonic()
                self._job_meta[identity] = {
                    "anchor_version": plan_anchor_version,
                    "expires_at": job.prepared_at + max(3.0, (total_steps + 5) * (CONTROL_DT / speed_f) + 2.0),
                }
                self._wbc_prev_mount_left = packed[-1, 0:7].copy()
                self._wbc_prev_mount_right = packed[-1, 8:15].copy()
                self._wbc_prev_grasp_left, _ = _wbc_grasp_pose(self._wbc_prev_mount_left)
                self._wbc_prev_grasp_right, _ = _wbc_grasp_pose(self._wbc_prev_mount_right)
                if self._wbc_player is None or (
                    self._wbc_player.active_identity is None and not self._wbc_player.nq and not self.pending
                ):
                    job.started.set_result(snap)
                self.pending.append(job)

            if self.chunk_shown:
                if self.view is not None:
                    self.view.predictions(actions_safe, anchor, self.kin.delta_t)
                if self.viser is not None:
                    self.viser.predictions(actions_safe, anchor, self.kin.delta_t)
            return job

        # Mode B: live Track 2 IK + joint streaming (or batch).
        try:
            safe_knots, stationary, self.timing, actions_safe = self._plan_track2(
                actions_arr, anchor, seed, previous, speed_f)
        except RuntimeError as exc:
            self._latch_submit_fault(str(exc))
            raise

        with self.lock:
            if self.watchdog.held or self.watchdog.fault_version != plan_fault_version or self.anchor20 is None:
                job = Job(0.0, None, None, skipped=True)
                job.started.set_result(None)
                job.done.set_result({**self.metrics, "skipped": "chunk cancelled by fault / home / reset"})
                return job
            self.lease = True
            self.gravity_mode = False
            if self.engine is not None and speed_f != self.speed and self.engine.active_identity is None and not self.engine.nq:
                self.engine = None
            if self.engine is None:
                self.speed = speed_f

            identity = max(time.monotonic(), self.last_identity + 1e-6)
            self.last_identity = identity
            job = Job(identity, safe_knots, stationary)
            job.prepared_at = time.monotonic()
            self.tail = safe_knots[-1].copy()
            self.prev = safe_knots[-2].copy()
            if self.engine is None or (self.engine.active_identity is None and not self.engine.nq and not self.pending):
                job.started.set_result(snap)
            self.pending.append(job)

        if self.chunk_shown:
            if self.view is not None:
                self.view.predictions(actions_safe, anchor, self.kin.delta_t)
            if self.viser is not None:
                self.viser.predictions(actions_safe, anchor, self.kin.delta_t)
        return job

    def execute(
        self,
        actions,
        anchor,
        on_tick: Callable[[dict[str, Any]], None] | None,
        speed: float = 1.0,
        on_start: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        # Track 1 requires a fresh SDK capture, including after a reset or fault.
        if anchor is not None and self.track == "track2":
            with self.lock:
                if self.anchor20 is None:
                    self.anchor20 = np.asarray(anchor, dtype=np.float64).reshape(20).copy()
        job = self.submit(actions, speed=speed, lookahead=True)
        snap = job.started.result()
        if on_start is not None:
            self._phase = snap
            on_start()
        while not job.done.done():
            time.sleep(CONTROL_DT)
            if on_tick is not None:
                on_tick(self.metrics)
        return job.done.result()

    def _ramp_to_track2(
        self,
        target16: np.ndarray,
        on_tick: Callable[[dict[str, Any]], None] | None,
        *,
        speed: float,
        if_away: bool = False,
        relax: bool = False,
    ) -> dict[str, Any]:
        if self.watchdog.held:
            raise RuntimeError("Station held")
        speed_f = self._playback_speed(speed)
        target = np.asarray(target16, dtype=np.float64).reshape(16).copy()
        with self.lock:
            q_cur = self._q16_meas.copy()
            version = self._anchor_version
        if if_away and float(np.max(np.abs(q_cur - target))) < math.radians(1):
            return {**self.metrics, "at_home": True}
        # Validate the full sweep before the first joint command, outside the control lock.
        path = np.stack([q_cur, target])
        if not np.isfinite(path).all() or np.any(path < self.ik_bounds[:, 0]) or np.any(path > self.ik_bounds[:, 1]):
            raise RuntimeError("Track 2 Home outside joint bounds")
        table = self.guardrails.config.z_table_g1
        mesh = MeshClearance(self.kin)
        issue = (self.guardrails.check_joint_path(self.kin, q_cur, target)
                 or mesh.check_path(q_cur, target, table))
        if issue:
            raise RuntimeError(f"Track 2 Home path rejected: {issue}")
        if mesh.minima["table_z"].distance_m < table + .010:
            raise RuntimeError("Track 2 Home path within 10 mm of table")
        self.hide_chunk()
        with self.lock:
            if (self.watchdog.held or not self.client.connected or self._feedback_source_received_s is None
                    or time.monotonic() - self._feedback_source_received_s > self.guardrails.config.stale_feedback_s
                    or version != self._anchor_version or np.max(np.abs(self._q16_meas - q_cur)) > .005):
                raise RuntimeError("Track 2 Home cancelled: feedback stale, held or pose changed during checks")
            self._drop_jobs_locked("home")
            self.engine = None
            self._wbc_player = None
            self.tail = None
            self.prev = None
            self._clear_anchor_locked()
            self.had_started = False
            self.gravity_mode = False
            self.lease = True
            self._prev_cmd16 = self._q16_meas.copy()
            q_start = self._q16_meas.copy()
            arm_idx = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
            max_dq = float(np.max(np.abs(target[arm_idx] - q_start[arm_idx])))
            dur_s = max(HOME_RAMP_S, max_dq / 0.30) / speed_f
            home_done = Future()
            self.home_done = home_done
            self._home_sample_t = time.monotonic()
            self._home_finish_t = None
            self.homing = QuinticRamp(q_start, target, duration_s=dur_s, start_time=self._home_sample_t)
        while not home_done.done():
            time.sleep(CONTROL_DT)
            if on_tick is not None:
                on_tick(self.metrics)
        if not home_done.result():
            raise RuntimeError("Track 2 Home interrupted")
        if relax:
            self.set_gravity(True)
        self.chunk_shown = True
        return dict(self.metrics)

    def _check_joint_home_path_safety(
        self,
        leg_start: np.ndarray,
        leg_target: np.ndarray,
        head_start: np.ndarray,
        head_target: np.ndarray,
        q16_start: np.ndarray,
        q16_target: np.ndarray,
    ) -> tuple[str, ...]:
        """Pre-check staged joint-space Home trajectory using MuJoCo MeshClearance + elbow/TCP checks."""
        for label, arr, bounds in (
            ("leg", leg_target, LEG_BOUNDS),
            ("head", head_target, HEAD_BOUNDS),
            ("arms", np.concatenate([q16_target[0:7], q16_target[8:15]]), ARM14_BOUNDS),
        ):
            if not np.all(np.isfinite(arr)):
                raise RuntimeError(f"Track 1 joint-space Home {label} target contains non-finite values")
            for idx, (lo, hi) in enumerate(bounds):
                if float(arr[idx]) < lo - 1e-6 or float(arr[idx]) > hi + 1e-6:
                    raise RuntimeError(
                        f"Track 1 joint-space Home {label}[{idx}]={float(arr[idx]):.4f} outside [{lo:.4f}, {hi:.4f}]"
                    )

        mesh = MeshClearance(self.kin)
        table_z = float(self.guardrails.config.z_table_g1)
        min_iad = float(self.guardrails.config.min_inter_arm_dist)
        l_elbow_id = int(self.kin.full_model.body("left_arm_link4").id)
        r_elbow_id = int(self.kin.full_model.body("right_arm_link4").id)
        tcp_l_id, tcp_r_id = self.kin._full_tcp_body_ids

        def _is_wrist_knuckle_pair(pair: tuple[str, str]) -> bool:
            a, b = sorted(pair)
            return (
                (a.startswith("left_arm_link5_") and b.startswith("left_arm_link7_"))
                or (a.startswith("right_arm_link5_") and b.startswith("right_arm_link7_"))
            )

        def _eval_pose(leg_s: np.ndarray, head_s: np.ndarray, q16_s: np.ndarray) -> str | None:
            res = mesh.evaluate(q16_s, leg_q=leg_s, head_q=head_s)
            thresholds = {
                "same_arm": 0.001,
                "inter_arm": 0.005,
                "arm_body": 0.005,
                "gripper_internal": -0.0005,
                "table_z": table_z + 0.005,
            }
            for kind, limit in thresholds.items():
                c = res[kind]
                if kind == "same_arm" and _is_wrist_knuckle_pair(c.pair):
                    # CAD convex hulls for link5/link7 overlap across the short wrist link6 knuckle.
                    continue
                if c.distance_m < limit:
                    return f"{kind}: {c.distance_m * 1000:.2f} mm < {limit * 1000:.2f} mm ({' / '.join(c.pair)})"
            if res["table_z"].distance_m < table_z + 0.010:
                return (
                    f"mesh within 10 mm of table ({res['table_z'].distance_m * 1000:.1f} mm < "
                    f"{(table_z + 0.010) * 1000:.1f} mm, {res['table_z'].pair[0]})"
                )
            with self.kin._fk_lock:
                self.kin._sync_full_data(q16_s, leg_q=leg_s, head_q=head_s)
                mujoco.mj_collision(self.kin.full_model, self.kin.full_data)
                d = self.kin.full_data
                for ci in range(int(d.ncon)):
                    if float(d.contact[ci].dist) < -0.002:
                        g1 = self.kin.full_model.geom(int(d.contact[ci].geom1)).name
                        g2 = self.kin.full_model.geom(int(d.contact[ci].geom2)).name
                        return f"mj_collision: {float(d.contact[ci].dist) * 1000:.2f} mm ({g1} / {g2})"
                p_l = d.xpos[tcp_l_id] + d.xmat[tcp_l_id].reshape(3, 3) @ T_TCP_TO_GRASP_OFFSET
                p_r = d.xpos[tcp_r_id] + d.xmat[tcp_r_id].reshape(3, 3) @ T_TCP_TO_GRASP_OFFSET
                min_tcp_z = float(min(p_l[2], p_r[2]))
                iad = float(np.linalg.norm(p_l - p_r))
                min_elbow_z = float(min(d.xpos[l_elbow_id][2], d.xpos[r_elbow_id][2]))
            if min_tcp_z < table_z + 0.010:
                return f"TCP below safe table clearance ({min_tcp_z:.3f} < {table_z + 0.010:.3f} m)"
            if iad < min_iad:
                return f"inter-arm distance below limit ({iad:.3f} < {min_iad:.3f} m)"
            if min_elbow_z < table_z + 0.010:
                return f"elbow below safe table clearance ({min_elbow_z:.3f} < {table_z + 0.010:.3f} m)"
            return None

        if float(np.max(np.abs(leg_start - leg_target))) > MOVE_HOME_LEG_HEAD_SKIP_EPS_RAD:
            for alpha in np.linspace(0.0, 1.0, 21):
                leg_s = leg_start + alpha * (leg_target - leg_start)
                issue = _eval_pose(leg_s, head_start, q16_start)
                if issue:
                    raise RuntimeError(f"Track 1 joint-space Home leg path rejected: {issue}")

        if float(np.max(np.abs(head_start - head_target))) > MOVE_HOME_LEG_HEAD_SKIP_EPS_RAD:
            for alpha in np.linspace(0.0, 1.0, 11):
                head_s = head_start + alpha * (head_target - head_start)
                issue = _eval_pose(leg_target, head_s, q16_start)
                if issue:
                    raise RuntimeError(f"Track 1 joint-space Home head path rejected: {issue}")

        q_open = q16_start.copy()
        q_open[[7, 15]] = q16_target[[7, 15]]
        first_issue: str | None = None
        for order in (("left_arm", "right_arm"), ("right_arm", "left_arm"), ("both",)):
            segs: list[tuple[np.ndarray, np.ndarray]] = []
            cur = q_open.copy()
            for grp in order:
                nxt = cur.copy()
                if grp == "left_arm":
                    nxt[0:7] = q16_target[0:7]
                elif grp == "right_arm":
                    nxt[8:15] = q16_target[8:15]
                else:
                    nxt[0:7] = q16_target[0:7]
                    nxt[8:15] = q16_target[8:15]
                segs.append((cur.copy(), nxt.copy()))
                cur = nxt
            order_issue: str | None = None
            for seg_a, seg_b in segs:
                max_dq = float(np.max(np.abs((seg_b - seg_a)[MeshClearance.ARM_SLICES])))
                n_samples = max(41, int(math.ceil(max_dq / 0.025)) + 1)
                for alpha in np.linspace(0.0, 1.0, n_samples):
                    q_s = seg_a + alpha * (seg_b - seg_a)
                    issue = _eval_pose(leg_target, head_target, q_s)
                    if issue:
                        order_issue = f"{'+'.join(order)}: {issue}"
                        break
                if order_issue:
                    break
            if order_issue is None:
                return order
            if first_issue is None:
                first_issue = order_issue
        raise RuntimeError(f"Track 1 joint-space Home path rejected: {first_issue}")

    def _home_track1(
        self, on_tick: Callable[[dict[str, Any]], None] | None, speed: float, relax: bool, if_away: bool,
    ) -> dict[str, Any]:
        # Validate requested speed without scaling the slow fixed joint-space reset speeds by 0.10x.
        self._playback_speed(speed)
        if self.leg_profile not in self.cfg.leg_profiles:
            raise RuntimeError(f"Missing leg_profiles[{self.leg_profile!r}] for Track 1 joint-space Home")
        if self.leg_profile not in self.cfg.home_profiles:
            raise RuntimeError(f"Missing home_profiles[{self.leg_profile!r}] for Track 1 joint-space Home")
        leg_target = np.asarray(self.cfg.leg_profiles[self.leg_profile], dtype=np.float64).reshape(5)
        head_target = np.asarray(self.cfg.head_q, dtype=np.float64).reshape(2)
        q16_target = self._home_q16.copy()
        guard = self.guardrails.config
        recoverable_local_live = {"wbc_torso_head_drift", "hpu_bridge"}

        with self.lock:
            state = self.client.latest_state()
            if (
                not self.client.connected
                or not state
                or state.get("feedback_ts") is None
                or not state.get("feedback_valid", True)
                or time.monotonic() - state["recv_ts"] > guard.stale_feedback_s
            ):
                raise RuntimeError("Track 1 Home requires fresh SDK feedback")
            blocking_live = {k: v for k, v in self.watchdog.live.items() if k not in recoverable_local_live}
            hpu_faults = state.get("faults") or {}
            blocking_hpu = {k: v for k, v in hpu_faults.items() if k not in RECOVERABLE_HOME_FAULTS}
            if blocking_live or blocking_hpu:
                detail = "; ".join(
                    [f"{k}: {v}" for k, v in blocking_live.items()]
                    + [f"hpu.{k}: {v}" for k, v in blocking_hpu.items()]
                )
                raise RuntimeError(f"Station held. Explicit Resume required before Track 1 Home ({detail})")
            leg_cur = np.asarray(state["leg_q"], dtype=np.float64).reshape(5)
            head_cur = np.asarray(state["head_q"], dtype=np.float64).reshape(2)
            q16_cur = _frame_to_q16(state)
            if (
                if_away
                and not self.jobs
                and not self.pending
                and not self.watchdog.held
                and not hpu_faults
                and float(np.max(np.abs(leg_cur - leg_target))) <= MOVE_HOME_LEG_HEAD_SKIP_EPS_RAD
                and float(np.max(np.abs(head_cur - head_target))) <= MOVE_HOME_LEG_HEAD_SKIP_EPS_RAD
                and float(np.max(np.abs(q16_cur[MeshClearance.ARM_SLICES] - q16_target[MeshClearance.ARM_SLICES]))) <= math.radians(1.0)
                and float(np.max(np.abs(q16_cur[[7, 15]] - q16_target[[7, 15]]))) <= AT_HOME_EPS
            ):
                return {**self.metrics, "at_home": True}

        arm_order = self._check_joint_home_path_safety(
            leg_cur, leg_target, head_cur, head_target, q16_cur, q16_target
        )
        self.hide_chunk()

        with self.lock:
            state_now = self.client.latest_state()
            hpu_faults_now = (state_now or {}).get("faults") or {}
            blocking_live = {k: v for k, v in self.watchdog.live.items() if k not in recoverable_local_live}
            blocking_hpu = {k: v for k, v in hpu_faults_now.items() if k not in RECOVERABLE_HOME_FAULTS}
            if not self.client.connected or blocking_live or blocking_hpu:
                raise RuntimeError("Track 1 Home cancelled: connection lost or blocking fault latched during checks")
            self._drop_jobs_locked("home")
            self._wbc_player = None
            self._clear_anchor_locked()
            self.lease = False
            self.gravity_mode = False
            self._homing_rpc_active = True

        arm_speed = 0.12
        leg_head_speed = MOVE_HOME_LEG_HEAD_SPEED_HARD_CAP
        leg_delta = float(np.max(np.abs(leg_target - leg_cur)))
        head_delta = float(np.max(np.abs(head_target - head_cur)))
        left_delta = float(np.max(np.abs(q16_target[0:7] - q16_cur[0:7])))
        right_delta = float(np.max(np.abs(q16_target[8:15] - q16_cur[8:15])))
        est_s = (leg_delta / leg_head_speed) + (head_delta / leg_head_speed) + (
            (left_delta + right_delta) / arm_speed
        ) + 30.0
        rpc_timeout_s = max(45.0, min(180.0, est_s))

        req_kwargs: dict[str, Any] = {
            "q14": np.concatenate([q16_target[0:7], q16_target[8:15]]).tolist(),
            "leg_q": leg_target.tolist(),
            "head_q": head_target.tolist(),
            "speed_rad_s": arm_speed,
            "leg_head_speed_rad_s": leg_head_speed,
            "open_grippers": True,
            "gripper_velocity_mps": float(self.cfg.track1_wbc.gripper_velocity_mps),
            "gripper_effort": float(self.cfg.track1_wbc.gripper_effort),
            "arm_order": list(arm_order),
            "allow_recovery": True,
            "is_blocking": True,
        }
        rpc_fut: Future = Future()

        def _invoke_move_home() -> None:
            try:
                rpc_fut.set_result(self.client.request("move_home", timeout_s=rpc_timeout_s, **req_kwargs))
            except Exception as exc:
                rpc_fut.set_exception(exc)

        worker = threading.Thread(target=_invoke_move_home, name="g1-track1-home", daemon=True)
        worker.start()
        try:
            while not rpc_fut.done():
                time.sleep(CONTROL_DT)
                if on_tick is not None:
                    on_tick(self.metrics)
            res = rpc_fut.result()

            if not isinstance(res, dict) or not res.get("ok"):
                raise RuntimeError(
                    f"Track 1 joint-space Home failed: {(res or {}).get('error') if isinstance(res, dict) else res}"
                )

            post_ts = time.monotonic()
            wait_deadline = post_ts + 1.0
            post_state = self.client.latest_state() or state
            while time.monotonic() < wait_deadline:
                cand = self.client.latest_state()
                if cand is not None and float(cand.get("recv_ts", 0.0)) > post_ts:
                    post_state = cand
                    break
                time.sleep(0.01)

            post_leg = np.asarray(post_state["leg_q"], dtype=np.float64).reshape(5)
            post_head = np.asarray(post_state["head_q"], dtype=np.float64).reshape(2)
            post_q16 = _frame_to_q16(post_state)
            self.kin.update_base_pose(post_leg, post_head, delta_t=self.delta_t, home_q16=self._home_q16)

            with self.lock:
                self._leg_q_ref = post_leg.copy()
                self._head_q_ref = post_head.copy()
                self._leg_q_meas = post_leg.copy()
                self._head_q_meas = post_head.copy()
                self._q16_meas = post_q16.copy()
                wbc_poses = post_state.get("wbc_poses") or {}
                if len(wbc_poses.get("lee_pose") or ()) == 7 and len(wbc_poses.get("ree_pose") or ()) == 7:
                    self._set_wbc_start(wbc_mount_poses(post_state))
                self._prev_cmd16 = post_q16.copy()
                self.hold_q16 = post_q16.copy()
                self._accepted_cmd16 = post_q16.copy()
                self._last_sent_grip_m = [None, None]
                self._wbc_stall_since = [None, None]
                self._wbc_tracking_err_since = [None, None]
                self._clear_anchor_locked()
                live = dict(self.watchdog.live)
                for k in recoverable_local_live:
                    live.pop(k, None)
                self.watchdog.update_live(live)
                self.watchdog.resume()
                self._intentional_hpu_hold = False
                self._hpu_resumed_at_s = time.monotonic()
                self._hpu_hold_sent_for_version = -1
                self.metrics = self._build_metrics()
        finally:
            with self.lock:
                self._homing_rpc_active = False

        if relax:
            self.set_gravity(True)
        self.chunk_shown = True
        return {**self.metrics, "home_mode": "joint_space", "steps": res.get("steps", [])}

    def home(
        self,
        on_tick: Callable[[dict[str, Any]], None] | None = None,
        speed: float = 1.0,
        relax: bool = False,
        if_away: bool = False,
        **_,
    ) -> dict[str, Any]:
        if self.readonly:
            return {**self.metrics, "readonly": True, "skipped": "readonly mode: no motor command sent"}
        if self.track == "track1":
            return self._home_track1(on_tick, speed, relax, if_away)
        with self.lock:
            local_live = {k: v for k, v in self.watchdog.live.items() if k != "hpu_bridge"}
        if not local_live and self.watchdog.held:
            if "hpu_bridge" in self.watchdog.faults or "command" in self.watchdog.faults:
                raise RuntimeError("Explicit Resume required after controller fault")
            self.resume()
        if self.watchdog.held:
            raise RuntimeError("Station held")
        self._release_intentional_hpu_hold()
        return self._ramp_to_track2(self._home_q16, on_tick, speed=speed, if_away=if_away, relax=relax)

    def zero(
        self,
        on_tick: Callable[[dict[str, Any]], None] | None = None,
        speed: float = 1.0,
        relax: bool = False,
        **_,
    ) -> dict[str, Any]:
        if self.readonly:
            return {**self.metrics, "readonly": True, "skipped": "readonly mode: no motor command sent"}
        if self.track == "track1":
            raise RuntimeError("zero() is only supported in track2 joint mode")
        return self._ramp_to_track2(G1_ZERO_Q16, on_tick, speed=speed, if_away=False, relax=relax)

    def reset(
        self,
        seed: int | None = None,
        task: str | None = None,
        variant: str | None = None,
        randomization: dict | None = None,
    ) -> dict[str, Any]:
        del variant, randomization
        if task is not None:
            self.task = self._check_task(task)
            self.prompt = TASKS[self.task]
        self.seed = self.seed + 1 if seed is None else int(seed)
        with self.lock:
            self._drop_jobs_locked("episode reset")
            self.engine = None
            self._wbc_player = None
            self.homing = None
            self.tail = None
            self.prev = None
            self._clear_anchor_locked()
            self.had_started = False
            self.idle_since = None
            self.last_dry_run = None
            if self.track == "track1":
                self._set_wbc_start(wbc_mount_poses(self._latest_frame))
            self.metrics = self._build_metrics()
        self.hide_chunk()
        self.chunk_shown = True
        return self.describe()

    def set_gravity(self, on: bool) -> dict[str, Any]:
        with self.lock:
            self.gravity_mode = bool(on)
            if self.gravity_mode:
                self.lease = False
                self._drop_jobs_locked("gravity hold")
                self.engine = None
                self._wbc_player = None
                self.homing = None
                self.tail = None
                self.prev = None
                self._clear_anchor_locked()
                self.had_started = False
                if not self.readonly:
                    self._intentional_hpu_hold = True
            self.metrics = self._build_metrics()
        if on and not self.readonly:
            self._send_hpu_hold("client_disconnect_or_gravity_hold")
        elif not on and not self.readonly:
            self._release_intentional_hpu_hold()
        return self.hardware()

    def hardware(self) -> dict[str, Any]:
        mode = "readonly" if self.readonly else ("hold" if (self.gravity_mode or self.watchdog.held) else self.track)
        return {
            "online": bool(self.client.connected),
            "gravity": bool(self.gravity_mode),
            "mode": mode,
            "readonly": bool(self.readonly),
            "track": self.track,
            "wbc_ready": bool(self.wbc_ready),
            "fault": self.fault_state(),
            "gripper": {
                "modes": ["FORCE_POS"],
                "torque_cap_nm": float(self.cfg.track1_wbc.gripper_effort),
                "velocity_limit_rad_s": float(self.cfg.track1_wbc.gripper_velocity_mps),
                "clog_limiter": False,
            },
        }

    def gripper_mode(self, mode: str | None, torque_cap_nm: float = 10.0) -> dict[str, Any]:
        del mode, torque_cap_nm
        return self.hardware()

    def gripper_velocity(self, rad_s: float = 0.2) -> dict[str, Any]:
        del rad_s
        return self.hardware()

    def fault_state(self) -> dict[str, Any]:
        return self.watchdog.fault_state()

    def resume(self) -> dict[str, Any]:
        with self.lock:
            local_live = {k: v for k, v in self.watchdog.live.items() if k != "hpu_bridge"}
            if local_live:
                return self.watchdog.fault_state()
        if not self.readonly:
            if not self.client.connected:
                return self.watchdog.fault_state()
            try:
                res = self.client.request("resume", timeout_s=2.0, ack_sdk_fault=True)
            except Exception:
                return self.watchdog.fault_state()
            if not res.get("ok") or res.get("held"):
                return self.watchdog.fault_state()
        with self.lock:
            self._intentional_hpu_hold = False
            self._hpu_resumed_at_s = time.monotonic()
            live = dict(self.watchdog.live)
            live.pop("hpu_bridge", None)
            self.watchdog.update_live(live)
            self._prev_cmd16 = self._q16_meas.copy()
            self._accepted_cmd16 = self._q16_meas.copy()
            self.hold_q16 = self._q16_meas.copy()
            self._last_sent_grip_m = [None, None]
            self._feedback_stall_since = [None, None]
            self._wbc_stall_since = [None, None]
            self._wbc_tracking_err_since = [None, None]
            state = self.watchdog.resume()
            if not state["held"]:
                self._hpu_hold_sent_for_version = -1
            return state

    def settle(self) -> None:
        self._settled = True
        self._start_mono_s = time.monotonic()

    def hide_chunk(self) -> None:
        self.chunk_shown = False
        if self.view is not None:
            self.view.clear_predictions()
        if self.viser is not None:
            self.viser.clear_predictions()

    def drain(self) -> None:
        pass

    def _pose(self) -> tuple[mujoco.MjModel | None, np.ndarray | None]:
        with self.lock:
            if self.view is None:
                return None, None
            self._sync_view_data_locked()
            return self.view_model, self.view.snapshot(self.view_data)[2]

    def _show(self, *, wait: bool = False) -> None:
        if self.viser is None or self.view is None:
            return
        with self.lock:
            self._sync_view_data_locked()
            pose = self.view.snapshot(self.view_data)[2]
            scene_num = self.view.scene
            done = self.view.touch
        fut = self.viser.show(self.view_model, pose, scene_num, done)
        if wait:
            fut.result(timeout=60.0)

    def view_frame(self, last: tuple | None) -> tuple[np.ndarray | None, tuple | None]:
        if self.view is None:
            return None, last
        with self.lock:
            self._sync_view_data_locked()
            pose_snap = self.view.snapshot(self.view_data)
        return self.view.view_frame(self.view_model, pose_snap, last)

    def close(self) -> None:
        self._stop = True
        if not self.readonly:
            self._send_hpu_hold("station_closed")
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        with self.lock:
            self._drop_jobs_locked("station closed")
        self.post.shutdown(wait=False)
        with contextlib.suppress(Exception):
            self.client.close()
        if self.view is not None:
            self.view.close()
        if self.viser is not None:
            self.viser.close()


def make(args: Any) -> GalbotG1RealStation:
    """Factory used by g1_ora.adapters.registry.load_adapter."""
    view = getattr(args, "view", True)
    view_port = getattr(args, "view_port", None)
    if not getattr(args, "viser", True):
        view_port = None
    return GalbotG1RealStation(
        config_path=getattr(args, "config", None),
        hpu_url=getattr(args, "hpu_url", None),
        readonly=bool(getattr(args, "readonly", True)),
        track=getattr(args, "track", None),
        batch=bool(getattr(args, "batch", False)),
        leg_profile=getattr(args, "leg_profile", None),
        head_tilt_deg=getattr(args, "head_tilt_deg", None),
        head_f_new=getattr(args, "head_f_new", None),
        head_cx=getattr(args, "head_cx", None),
        head_cy=getattr(args, "head_cy", None),
        left_wrist_rot=getattr(args, "left_wrist_rot", None),
        right_wrist_rot=getattr(args, "right_wrist_rot", None),
        camera_profile=getattr(args, "camera_profile", "yam_box") or "yam_box",
        view=bool(view),
        view_port=view_port,
        guardrail_mode=getattr(args, "guardrail_mode", "dry_run") or "dry_run",
        task=getattr(args, "task", "tabletop_pick_place") or "tabletop_pick_place",
        seed=int(getattr(args, "seed", 0)),
        preset=getattr(args, "preset", "real") or "real",
        max_playback_speed=float(getattr(args, "max_speed_scale", 1.0)),
        z_margin=getattr(args, "z_margin", None),
        min_inter_arm_dist=getattr(args, "min_inter_arm_dist", None),
    )
