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
from dataclasses import dataclass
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
from g1_ora.hpu_bridge.protocol import HpuBridgeClient  # noqa: E402
from g1_ora.kinematics.frame_align import (  # noqa: E402
    decode_action_chunk,
    grasp_pose_to_mount_pose,
    ora_grip_to_mujoco,
    ora_grip_to_sdk_width,
    sdk_width_to_ora_grip,
    stationary_arm_mask,
    stationary_arm_mask_variable,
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
    G1ArmIK7DoF,
    QuinticRamp,
    q16_to_q14,
)
from g1_ora.safety.guardrails import (  # noqa: E402
    GuardrailConfig,
    SafetyGuardrails,
    WatchdogMonitor,
)
from g1_ora.sim.scene import set_pose_and_sync_state  # noqa: E402
from g1_ora.sim.view import G1StationView  # noqa: E402
from g1_ora.sim.viser_view import G1ViserView  # noqa: E402
from g1_ora.vision.camera_align import G1CameraPipeline, HeadFisheyeCalib  # noqa: E402

CONTROL_DT = 1.0 / 30.0
IDLE_FROM_REST_S = 1.0
AT_HOME_EPS = 0.05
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
    ) -> None:
        self.period = float(period)
        self.max_step_m = max(float(max_step_m), 1e-4)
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

        self._active = chunk
        self._row = 0
        self.events.append((chunk.identity, 0, int(chunk.left_poses.shape[0]), now))

        dist = max(
            float(np.linalg.norm(chunk.left_poses[0, :3] - self._left_pos[:3])),
            float(np.linalg.norm(chunk.right_poses[0, :3] - self._right_pos[:3])),
        )
        ang = max(
            _quat_angle_xyzw(chunk.left_poses[0, 3:7], self._left_pos[3:7]),
            _quat_angle_xyzw(chunk.right_poses[0, 3:7], self._right_pos[3:7]),
        )
        if dist > 1e-4 or ang > 1e-3:
            steps = max(1, int(math.ceil(dist / self.max_step_m)))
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
        self._deadline = t0 + self.period
        self._seg_l0 = c.left_poses[self._row].copy()
        self._seg_r0 = c.right_poses[self._row].copy()
        self._seg_g0 = c.grips[self._row].copy()
        if self._row + 1 < c.left_poses.shape[0]:
            self._seg_l1 = c.left_poses[self._row + 1].copy()
            self._seg_r1 = c.right_poses[self._row + 1].copy()
            self._seg_g1 = c.grips[self._row + 1].copy()
        else:
            self._seg_l1 = self._seg_l0.copy()
            self._seg_r1 = self._seg_r0.copy()
            self._seg_g1 = self._seg_g0.copy()

    def sample(self, now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_now = float(now)
        if self._active is None:
            if not self._queue:
                return self._left_pos.copy(), self._right_pos.copy(), self._grip_pos.copy()
            self._start_chunk(t_now)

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

        return self._left_pos.copy(), self._right_pos.copy(), self._grip_pos.copy()


def _frame_to_q16(frame: dict[str, Any]) -> np.ndarray:
    left = np.asarray(frame["left_arm"], dtype=np.float64).reshape(7)
    right = np.asarray(frame["right_arm"], dtype=np.float64).reshape(7)
    widths = frame.get("gripper_widths_m") or [0.085, 0.085]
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
        self.max_playback_speed: float = float(np.clip(float(max_playback_speed), 0.25, 1.0))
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

        if guardrail_mode == "dry_run":
            g_cfg = GuardrailConfig.for_real_dry_run(z_table_g1=float(self.cfg.z_table_g1))
        elif guardrail_mode == "tabletop":
            g_cfg = GuardrailConfig.for_real_tabletop(z_table_g1=float(self.cfg.z_table_g1))
        else:
            raise ValueError(f"Unknown guardrail_mode {guardrail_mode!r} (expected 'dry_run' or 'tabletop')")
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
                if self.track == "track1" and not self.wbc_ready:
                    raise RuntimeError(
                        "Track 1 WBC is unavailable (wbc_ready=False). Ensure the G1 robot is in "
                        "WORKING_MODE (not DATA_COLLECTION_MODE) so WBC end-effector poses are active."
                    )
        except Exception:
            with contextlib.suppress(Exception):
                self.client.close()
            raise

        self.name = f"Galbot G1 Real ({self.track}, {'readonly' if self.readonly else 'live'})"

        hpu_safety = self.hpu_info.get("safety") or {}
        if isinstance(hpu_safety, dict) and hpu_safety:
            hpu_zf = hpu_safety.get("z_floor")
            if isinstance(hpu_zf, (int, float)) and float(hpu_zf) > g_cfg.z_floor + 1e-4:
                self.guardrail_mismatch_warnings.append(
                    f"HPU z_floor ({float(hpu_zf):.3f} m) > PC z_floor ({g_cfg.z_floor:.3f} m); "
                    "pass matching --z-margin to HPU bridge"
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

        print(
            f"[g1-real] track={self.track} readonly={self.readonly} guardrail_mode={self.guardrail_mode} "
            f"camera_profile={self.camera_profile} "
            f"z_floor={g_cfg.z_floor:.3f}m ({g_cfg.z_table_g1:.3f}+{g_cfg.z_margin:.3f}) "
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
        self.lease: bool = False

        self.hold_q16: np.ndarray = q16_meas.copy()
        self._prev_cmd16: np.ndarray = q16_meas.copy()
        self._last_sent_grip_m: list[float | None] = [None, None]
        self._batch_sent_ids: set[float] = set()

        (p_l0, r_l0), (p_r0, r_r0) = self.kin.tcp_poses(q16_meas)
        self._wbc_hold_left: np.ndarray = pose_to_mount_xyzw(p_l0, r_l0)
        self._wbc_hold_right: np.ndarray = pose_to_mount_xyzw(p_r0, r_r0)
        wbc_poses_init = init_frame.get("wbc_poses") or {}
        lee_init = wbc_poses_init.get("lee_pose")
        ree_init = wbc_poses_init.get("ree_pose")
        if (
            self.wbc_ready
            and isinstance(lee_init, (list, tuple))
            and len(lee_init) == 7
            and isinstance(ree_init, (list, tuple))
            and len(ree_init) == 7
            and np.all(np.isfinite(lee_init))
            and np.all(np.isfinite(ree_init))
        ):
            lee_arr = np.asarray(lee_init, dtype=np.float64)
            ree_arr = np.asarray(ree_init, dtype=np.float64)
            ln = float(np.linalg.norm(lee_arr[3:7]))
            rn = float(np.linalg.norm(ree_arr[3:7]))
            if ln > 1e-6 and rn > 1e-6:
                lee_arr[3:7] /= ln
                ree_arr[3:7] /= rn
                self._wbc_hold_left = lee_arr
                self._wbc_hold_right = ree_arr
        self._wbc_tail_left: np.ndarray | None = None
        self._wbc_tail_right: np.ndarray | None = None
        self._wbc_prev_grasp_left: np.ndarray = p_l0.copy()
        self._wbc_prev_grasp_right: np.ndarray = p_r0.copy()
        self._wbc_player: _Track1PosePlayer | None = None

        self.engine: FOHChunkPlayer | None = None
        self.homing: QuinticRamp | None = None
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
                and frame.get("left_arm") is not None
                and frame.get("right_arm") is not None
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
        return {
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
        }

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

    def _drop_jobs_locked(self, reason: str) -> None:
        for job in list(self.jobs.values()) + list(self.pending):
            for fut in (job.started, job.done):
                if not fut.done():
                    fut.set_result(None)
        self.jobs.clear()
        self.pending.clear()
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
            state_pkt = self.client.latest_state()
            frame = self.client.latest_frame()
            telemetry = state_pkt if state_pkt is not None else frame
            need_hold_reason: str | None = None
            finished_home: Future | None = None

            if telemetry is not None:
                try:
                    q16_meas = _frame_to_q16(telemetry)
                    leg_q_meas = np.asarray(telemetry["leg_q"], dtype=np.float64).reshape(5)
                    head_q_meas = np.asarray(telemetry["head_q"], dtype=np.float64).reshape(2)
                except Exception as exc:
                    q16_meas = None
                    leg_q_meas = None
                    head_q_meas = None
                    self.watchdog.latch_fault("hpu_frame", f"invalid HPU telemetry: {exc}", active=True)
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
                    feedback_ts = (
                        (now if in_settle else state_recv_ts)
                        if telemetry.get("feedback_ts") is not None
                        else None
                    )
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
                        q_cmd_check = self._prev_cmd16 if actively_commanding else None
                        live = self.watchdog.check_real_safety(
                            now,
                            q16_meas,
                            local_frame_times,
                            feedback_ts,
                            q_cmd=q_cmd_check,
                            leg_q=leg_q_meas,
                            leg_q_ref=self._leg_q_ref,
                            head_q=head_q_meas,
                            head_q_ref=self._head_q_ref,
                            last_heartbeat_s=hb_ts,
                            track=self.track,
                        )
                        hpu_faults = telemetry.get("faults") or {}
                        has_hpu_faults = bool(hpu_faults)
                        unexpected_hpu_hold = (
                            bool(telemetry.get("held"))
                            and not self._intentional_hpu_hold
                            and not self.gravity_mode
                            and state_recv_ts >= self._hpu_resumed_at_s
                        )
                        if has_hpu_faults or unexpected_hpu_hold:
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
                            if not self.readonly and self._hpu_hold_sent_for_version != self.watchdog.fault_version:
                                self._hpu_hold_sent_for_version = self.watchdog.fault_version
                                need_hold_reason = "; ".join(f"{k}: {v}" for k, v in live.items()) or "watchdog_fault"
                                print(f"[watchdog] latched hold: {need_hold_reason}", flush=True)
                            if self.jobs or self.pending or self.home_done is not None:
                                detail = "; ".join(f"{f['device']}: {f['detail']}" for f in self.fault_state()["faults"])
                                self._fail_jobs_locked(RuntimeError(f"Station held: {detail}"))
                                self.engine = None
                                self._wbc_player = None
                                self.homing = None
                                self.tail = None
                                self.prev = None
                                self.anchor20 = None
                                self._wbc_tail_left = None
                                self._wbc_tail_right = None
                        elif not self.readonly and self.lease and not self.gravity_mode:
                            if self.track == "track2":
                                finished_home, need_hold_reason = self._step_track2_locked(now, q16_meas)
                            else:
                                finished_home, need_hold_reason = self._step_track1_locked(now, q16_meas)

                        self.metrics = self._build_metrics()
                        tap = self.rec_tap
                        if tap is not None:
                            tap(now, None, q16_to_q14(q16_meas), q16_to_q14(self._prev_cmd16))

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

    def _send_grippers_if_needed(self, g_left_ora: float, g_right_ora: float) -> None:
        w_l = ora_grip_to_sdk_width(g_left_ora)
        w_r = ora_grip_to_sdk_width(g_right_ora)
        for idx, (side, width) in enumerate((("left", w_l), ("right", w_r))):
            prev = self._last_sent_grip_m[idx]
            if prev is None or abs(width - prev) > GRIP_SEND_EPS_M:
                self.client.send(
                    "cmd_gripper",
                    side=side,
                    width_m=float(width),
                    velocity_mps=float(self.cfg.track1_wbc.gripper_velocity_mps),
                    effort=float(self.cfg.track1_wbc.gripper_effort),
                )
                self._last_sent_grip_m[idx] = float(width)

    def _clamp_measured_lead(self, q_target: np.ndarray, q_meas: np.ndarray) -> np.ndarray:
        """Keep streamed arm targets within safe carrot lead of measured joints so HPU never faults on PVT lag."""
        max_lead = max(0.02, min(0.07, float(self.guardrails.config.max_joint_step_rad) * 0.9))
        out = q_target.copy()
        for sl in (slice(0, 7), slice(8, 15)):
            delta = np.clip(out[sl] - q_meas[sl], -max_lead, max_lead)
            out[sl] = np.clip(q_meas[sl] + delta, self.ik_bounds[sl, 0], self.ik_bounds[sl, 1])
        return out

    def _step_track2_locked(self, now: float, q16_meas: np.ndarray) -> tuple[Future | None, str | None]:
        finished_home: Future | None = None
        if self.homing is not None:
            q_cmd, done = self.homing.sample(now)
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
            self.client.send(
                "cmd_joints",
                left_arm=q_send[0:7].tolist(),
                right_arm=q_send[8:15].tolist(),
                time_from_start_s=0.0,
            )
            self._send_grippers_if_needed(float(safe_q[7]), float(safe_q[15]))
            if done:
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
                self.client.send("cmd_joints_batch", points=points, times_from_start_s=times)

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
            self.client.send(
                "cmd_joints",
                left_arm=q_send[0:7].tolist(),
                right_arm=q_send[8:15].tolist(),
                time_from_start_s=0.0,
            )
        self._send_grippers_if_needed(float(safe_q[7]), float(safe_q[15]))

        for identity, row, count, _ in e.events:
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
                self._batch_sent_ids.discard(identity)
        e.events.clear()

        idle = e.active_identity is None and not e.nq and not self.pending
        self.idle_since = (self.idle_since or now) if idle else None
        return None, None

    def _step_track1_locked(self, now: float, q16_meas: np.ndarray) -> tuple[Future | None, str | None]:
        del q16_meas
        if self._wbc_player is None:
            if not self.pending:
                return None, None
            self._wbc_player = _Track1PosePlayer(
                CONTROL_DT / self.speed,
                self._wbc_hold_left,
                self._wbc_hold_right,
                self._prev_cmd16[[7, 15]],
                now,
                max_step_m=self.guardrails.config.max_tcp_step_m,
            )
        p = self._wbc_player
        while self.pending and not p.nq:
            job = self.pending.popleft()
            assert job.knots is not None and job.stationary is not None
            # For Track 1, job.knots stores (H, 16): [left_xyzw(7), g_l, right_xyzw(7), g_r].
            left_poses = job.knots[:, 0:7]
            right_poses = job.knots[:, 8:15]
            grips = job.knots[:, [7, 15]]
            p.enqueue(
                job.identity,
                left_poses,
                right_poses,
                grips,
                stationary_arms=(bool(job.stationary[0]), bool(job.stationary[1])),
            )
            self.jobs[job.identity] = job

        left_xyzw, right_xyzw, grips = p.sample(now)
        self._wbc_hold_left = left_xyzw.copy()
        self._wbc_hold_right = right_xyzw.copy()
        self._prev_cmd16[7] = float(grips[0])
        self._prev_cmd16[15] = float(grips[1])

        self.client.send(
            "cmd_ee_wbc",
            left_pose_xyzw=left_xyzw.tolist(),
            right_pose_xyzw=right_xyzw.tolist(),
            ee_frames=list(self.cfg.track1_wbc.ee_frames),
            reference_frames=list(self.cfg.track1_wbc.reference_frames),
        )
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
            "state_dim": 20,
            "preset": self.preset_name,
            "presets": {"real": PRESETS["real"]},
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
        images, q16, t_copy = self._process_frame(snap["frame"])
        state = np.asarray(self.kin.encode_q16(q16), dtype=np.float32)
        q14 = q16_to_q14(q16)
        jpegs = [jpeg_fn(im) for im in images] if jpeg_fn is not None else None
        with self.lock:
            self.anchor20 = state.astype(np.float64)
        out: dict[str, Any] = {
            "images": images,
            "state": state,
            "q": q14,
            "metrics": snap["metrics"],
            "prompt": self.prompt,
            "t_copy": t_copy,
        }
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
                self.post.submit(self._observe, snap, jpeg_fn).add_done_callback(_done)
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
            self.anchor20 = None
        self._send_hpu_hold(detail)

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
            if outcome.warnings:
                actions_safe[row_idx, 0:3] = (outcome.p_left + self.kin.delta_t) - anchor[0:3]
                actions_safe[row_idx, 10:13] = (outcome.p_right + self.kin.delta_t) - anchor[10:13]
            safe_goals.append(((outcome.p_left, r_l, g_l), (outcome.p_right, r_r, g_r)))
            p_l_prev = outcome.p_left
            p_r_prev = outcome.p_right
        return safe_goals, actions_safe, warnings, fault_tripped, reasons

    def submit(self, actions, speed: float = 1.0, lookahead: bool = True) -> Job:
        del lookahead
        if self.watchdog.held:
            detail = "; ".join(f"{f['device']}: {f['detail']}" for f in self.fault_state()["faults"])
            raise RuntimeError(f"Station held ({detail}): Resume or Home")
        if not self.readonly:
            self._release_intentional_hpu_hold()

        speed_f = float(speed)
        if not np.isfinite(speed_f) or not (0.25 <= speed_f <= 1.0):
            raise ValueError(f"Playback speed must be between 0.25 and 1.0, got {speed}")
        if speed_f > self.max_playback_speed + 1e-6 and not self._speed_cap_warned:
            print(
                f"[speed] UI requested {speed_f:.2f}x, capped to --max-speed-scale={self.max_playback_speed:.2f}x",
                flush=True,
            )
            self._speed_cap_warned = True
        speed_f = min(speed_f, self.max_playback_speed)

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
            snap = self._snapshot_locked()
            rest = (
                self.engine is None
                and self._wbc_player is None
                or (self.idle_since is not None and now - self.idle_since > IDLE_FROM_REST_S)
            )
            seed = measured if self.tail is None else self.tail.copy()
            previous = None if rest or self.prev is None else self.prev.copy()
            p_l_prev_wbc = self._wbc_prev_grasp_left.copy()
            p_r_prev_wbc = self._wbc_prev_grasp_right.copy()

        # Mode A: readonly Phase 3a dry-run (ZERO write RPCs to HPU).
        if self.readonly:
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
                raise RuntimeError(f"Cartesian guardrail rejected dry-run chunk: {'; '.join(reasons)}")

            safe_seed = np.clip(measured, self.ik_bounds[:, 0], self.ik_bounds[:, 1])
            knots, stationary, ik_metrics = self.kin.plan(actions_safe, anchor, safe_seed, None)
            wbc_left = [pose_to_mount_xyzw(p_l, r_l).tolist() for (p_l, r_l, _), _ in safe_goals]
            wbc_right = [pose_to_mount_xyzw(p_r, r_r).tolist() for _, (p_r, r_r, _) in safe_goals]
            (p_l_last, _, _), (p_r_last, _, _) = safe_goals[-1]

            elbow_min_z = float("inf")
            elbow_clearance_ok = True
            for row_idx in range(knots.shape[0]):
                p_el_l, p_el_r = self.kin.elbow_positions(knots[row_idx])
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
                "ik_delta_q_left": (knots[-1, 0:7] - safe_seed[0:7]).tolist(),
                "ik_delta_q_right": (knots[-1, 8:15] - safe_seed[8:15]).tolist(),
                "wbc_mount_left_xyzw": wbc_left,
                "wbc_mount_right_xyzw": wbc_right,
                "wbc_mount_left_last_xyzw": wbc_left[-1],
                "wbc_mount_right_last_xyzw": wbc_right[-1],
                "gripper_left_sdk_m": float(ora_grip_to_sdk_width(float(knots[-1, 7]))),
                "gripper_right_sdk_m": float(ora_grip_to_sdk_width(float(knots[-1, 15]))),
                "guardrail_warnings": warnings,
                "ik_metrics": ik_metrics,
                "stationary": stationary.tolist(),
                "elbow_min_z_m": float(elbow_min_z),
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
            job.started.set_result(snap)
            job.done.set_result({**self.metrics, "readonly_dry_run": True, "last_dry_run": self.last_dry_run})
            return job

        # Mode C: live Track 1 WBC xyzw mount pose streaming.
        if self.track == "track1":
            t0 = time.monotonic()
            safe_goals, actions_safe, warnings, fault_tripped, reasons = self._check_cartesian_goals(
                actions_arr, anchor, p_l_prev_wbc, p_r_prev_wbc
            )
            if fault_tripped:
                detail = f"Track 1 Cartesian guardrail rejected chunk: {'; '.join(reasons)}"
                self._latch_submit_fault(detail)
                raise RuntimeError(detail)

            h = len(safe_goals)
            packed = np.empty((h, 16), dtype=np.float64)
            for row_idx, ((p_l, r_l, g_l), (p_r, r_r, g_r)) in enumerate(safe_goals):
                packed[row_idx, 0:7] = pose_to_mount_xyzw(p_l, r_l)
                packed[row_idx, 7] = float(np.clip(g_l, 0.0, 1.0))
                packed[row_idx, 8:15] = pose_to_mount_xyzw(p_r, r_r)
                packed[row_idx, 15] = float(np.clip(g_r, 0.0, 1.0))

            stationary = stationary_arm_mask(actions_arr) if h == 5 else stationary_arm_mask_variable(actions_arr)
            self.timing = {"plan_ms": (time.monotonic() - t0) * 1e3, "track": "track1", "warnings": warnings}

            with self.lock:
                if self.anchor20 is None:
                    job = Job(0.0, None, None, skipped=True)
                    job.started.set_result(None)
                    job.done.set_result({**self.metrics, "skipped": "chunk cancelled by reset"})
                    return job
                self.lease = True
                self.gravity_mode = False
                if (
                    self._wbc_player is not None
                    and speed_f != self.speed
                    and self._wbc_player.active_identity is None
                    and not self._wbc_player.nq
                ):
                    self._wbc_player = None
                if self._wbc_player is None:
                    self.speed = speed_f

                identity = max(time.monotonic(), self.last_identity + 1e-6)
                self.last_identity = identity
                job = Job(identity, packed, stationary)
                job.prepared_at = time.monotonic()
                self._wbc_prev_grasp_left = np.asarray(safe_goals[-1][0][0], dtype=np.float64).copy()
                self._wbc_prev_grasp_right = np.asarray(safe_goals[-1][1][0], dtype=np.float64).copy()
                self._wbc_tail_left = packed[-1, 0:7].copy()
                self._wbc_tail_right = packed[-1, 8:15].copy()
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
        t0 = time.monotonic()
        (p_l_prev, _), (p_r_prev, _) = self.kin.tcp_poses(seed)
        safe_goals, actions_safe, warnings, fault_tripped, reasons = self._check_cartesian_goals(
            actions_arr, anchor, p_l_prev, p_r_prev
        )
        if fault_tripped:
            detail = f"Track 2 Cartesian guardrail rejected chunk: {'; '.join(reasons)}"
            self._latch_submit_fault(detail)
            raise RuntimeError(detail)

        safe_seed = np.clip(seed, self.ik_bounds[:, 0], self.ik_bounds[:, 1])
        knots, stationary, ik_metrics = self.kin.plan(actions_safe, anchor, safe_seed, previous)

        q_prev_knot = safe_seed
        safe_knots = np.empty_like(knots)
        elbow_min_z = float("inf")
        elbow_clearance_ok = True
        elbow_hard_floor = self.guardrails.config.z_table_g1 + 0.01
        for row_idx in range(knots.shape[0]):
            safe_q, j_warn, j_fault = self.guardrails.filter_joint_command(
                q_prev_knot, knots[row_idx], self.ik_bounds, dt=CONTROL_DT / speed_f
            )
            if j_fault:
                detail = f"Joint guardrail fault: {'; '.join(j_warn)}"
                self._latch_submit_fault(detail)
                raise RuntimeError(detail)
            p_el_l, p_el_r = self.kin.elbow_positions(safe_q)
            row_el_min = min(float(p_el_l[2]), float(p_el_r[2]))
            elbow_min_z = min(elbow_min_z, row_el_min)
            el_ok, el_warn = self.guardrails.check_elbow_clearance(p_el_l, p_el_r)
            if not el_ok:
                elbow_clearance_ok = False
                if not np.isfinite(row_el_min) or row_el_min < elbow_hard_floor:
                    detail = f"Elbow clearance guardrail fault: {'; '.join(el_warn)}"
                    self._latch_submit_fault(detail)
                    raise RuntimeError(detail)
            safe_knots[row_idx] = safe_q
            q_prev_knot = safe_q

        if safe_knots.shape[0] == 1:
            safe_knots = np.repeat(safe_knots, 2, axis=0)

        self.timing = {
            "plan_ms": (time.monotonic() - t0) * 1e3,
            "elbow_min_z_m": float(elbow_min_z),
            "elbow_clearance_ok": bool(elbow_clearance_ok),
            "warnings": warnings,
            **ik_metrics,
        }

        with self.lock:
            if self.anchor20 is None:
                job = Job(0.0, None, None, skipped=True)
                job.started.set_result(None)
                job.done.set_result({**self.metrics, "skipped": "chunk cancelled by home / reset"})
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
        if anchor is not None:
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
        if_away: bool = False,
        relax: bool = False,
    ) -> dict[str, Any]:
        target = np.asarray(target16, dtype=np.float64).reshape(16).copy()
        if if_away:
            with self.lock:
                q_cur = self._q16_meas.copy()
            if float(np.max(np.abs(q_cur - target))) < AT_HOME_EPS:
                return {**self.metrics, "at_home": True}
        self.hide_chunk()
        with self.lock:
            self._drop_jobs_locked("home")
            self.engine = None
            self._wbc_player = None
            self.tail = None
            self.prev = None
            self.anchor20 = None
            self.had_started = False
            self.gravity_mode = False
            self.lease = True
            self._prev_cmd16 = self._q16_meas.copy()
            q_start = self._q16_meas.copy()
            arm_idx = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
            max_dq = float(np.max(np.abs(target[arm_idx] - q_start[arm_idx])))
            dur_s = max(HOME_RAMP_S, max_dq / 0.30)
            home_done = Future()
            self.home_done = home_done
            self.homing = QuinticRamp(q_start, target, duration_s=dur_s, start_time=time.monotonic())
        while not home_done.done():
            time.sleep(CONTROL_DT)
            if on_tick is not None:
                on_tick(self.metrics)
        home_done.result()
        if relax:
            self.set_gravity(True)
        self.chunk_shown = True
        return dict(self.metrics)

    def home(
        self,
        on_tick: Callable[[dict[str, Any]], None] | None = None,
        speed: float = 1.0,
        relax: bool = False,
        if_away: bool = False,
        **_,
    ) -> dict[str, Any]:
        del speed
        if self.readonly:
            return {**self.metrics, "readonly": True, "skipped": "readonly mode: no motor command sent"}
        with self.lock:
            local_live = {k: v for k, v in self.watchdog.live.items() if k != "hpu_bridge"}
        if not local_live and self.watchdog.held:
            self.resume()
        self._release_intentional_hpu_hold()
        if self.track == "track1":
            (p_l, r_l), (p_r, r_r) = self.kin.tcp_poses(self._home_q16)
            l_xyzw = pose_to_mount_xyzw(p_l, r_l)
            r_xyzw = pose_to_mount_xyzw(p_r, r_r)
            with self.lock:
                self._drop_jobs_locked("home")
                self._wbc_player = _Track1PosePlayer(
                    CONTROL_DT,
                    self._wbc_hold_left,
                    self._wbc_hold_right,
                    self._prev_cmd16[[7, 15]],
                    time.monotonic(),
                    max_step_m=min(self.guardrails.config.max_tcp_step_m, 0.010),
                )
                self._wbc_prev_grasp_left = p_l.copy()
                self._wbc_prev_grasp_right = p_r.copy()
                self.anchor20 = None
                self.lease = True
                self.gravity_mode = False
                job = Job(
                    max(time.monotonic(), self.last_identity + 1e-6),
                    np.concatenate([l_xyzw, [0.0], r_xyzw, [0.0]], axis=0).reshape(1, 16),
                    np.zeros(2, dtype=bool),
                )
                self.last_identity = job.identity
                self.pending.append(job)
            while not job.done.done():
                time.sleep(CONTROL_DT)
                if on_tick is not None:
                    on_tick(self.metrics)
            if relax:
                self.set_gravity(True)
            return dict(self.metrics)
        return self._ramp_to_track2(self._home_q16, on_tick, if_away=if_away, relax=relax)

    def zero(
        self,
        on_tick: Callable[[dict[str, Any]], None] | None = None,
        speed: float = 1.0,
        relax: bool = False,
        **_,
    ) -> dict[str, Any]:
        del speed
        if self.readonly:
            return {**self.metrics, "readonly": True, "skipped": "readonly mode: no motor command sent"}
        if self.track == "track1":
            raise RuntimeError("zero() is only supported in track2 joint mode")
        return self._ramp_to_track2(G1_ZERO_Q16, on_tick, if_away=False, relax=relax)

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
            self.anchor20 = None
            self._wbc_tail_left = None
            self._wbc_tail_right = None
            self.had_started = False
            self.idle_since = None
            self.last_dry_run = None
            (p_l, r_l), (p_r, r_r) = self.kin.tcp_poses(self._q16_meas)
            self._wbc_hold_left = pose_to_mount_xyzw(p_l, r_l)
            self._wbc_hold_right = pose_to_mount_xyzw(p_r, r_r)
            wbc_poses = self._latest_frame.get("wbc_poses") or {}
            lee = wbc_poses.get("lee_pose")
            ree = wbc_poses.get("ree_pose")
            if (
                self.wbc_ready
                and isinstance(lee, (list, tuple))
                and len(lee) == 7
                and isinstance(ree, (list, tuple))
                and len(ree) == 7
                and np.all(np.isfinite(lee))
                and np.all(np.isfinite(ree))
            ):
                lee_arr = np.asarray(lee, dtype=np.float64)
                ree_arr = np.asarray(ree, dtype=np.float64)
                ln = float(np.linalg.norm(lee_arr[3:7]))
                rn = float(np.linalg.norm(ree_arr[3:7]))
                if ln > 1e-6 and rn > 1e-6:
                    lee_arr[3:7] /= ln
                    ree_arr[3:7] /= rn
                    self._wbc_hold_left = lee_arr
                    self._wbc_hold_right = ree_arr
            self._wbc_prev_grasp_left = p_l.copy()
            self._wbc_prev_grasp_right = p_r.copy()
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
                self.anchor20 = None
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
        if not local_live and not self.readonly and self.client.connected:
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
        with self.lock:
            self._prev_cmd16 = self._q16_meas.copy()
            self.hold_q16 = self._q16_meas.copy()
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
