"""7-DoF Mink+DAQP inverse kinematics, FOH chunk playback, and quintic ramps for Galbot G1."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mink
import mujoco
import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from g1_ora.kinematics.frame_align import (
    DELTA_T_DEFAULT,
    T_TCP_TO_GRASP_OFFSET,
    decode_action_chunk,
    encode_state20,
    ora_grip_to_mujoco,
    stationary_arm_mask,
    stationary_arm_mask_variable,
)

DEFAULT_G1_XML = Path("/home/galbot/galbot_ws/src/galbot_one_golf_description/mjcf/galbot_one_golf_fixed_base.xml")

LEG_JOINTS: tuple[str, ...] = ("leg_joint1", "leg_joint2", "leg_joint3", "leg_joint4", "leg_joint5")
DEFAULT_LEG_Q: np.ndarray = np.array([0.65, 1.60, 0.95, 0.0, 0.0], dtype=np.float64)
LOW_LEG_Q: np.ndarray = np.array([0.25, 0.65, 0.40, 0.0, 0.0], dtype=np.float64)

HEAD_JOINTS: tuple[str, ...] = ("head_joint1", "head_joint2")
DEFAULT_HEAD_Q: np.ndarray = np.array([0.0, 0.45], dtype=np.float64)

LEFT_ARM_JOINTS: tuple[str, ...] = tuple(f"left_arm_joint{i}" for i in range(1, 8))
RIGHT_ARM_JOINTS: tuple[str, ...] = tuple(f"right_arm_joint{i}" for i in range(1, 8))
GRIPPER_JOINTS: tuple[str, ...] = ("left_gripper_joint", "right_gripper_joint")

G1_HOME_Q16: np.ndarray = np.array(
    [
        -0.7685,
        0.3282,
        1.6733,
        -2.5082,
        -1.4358,
        0.3064,
        -0.4721,
        0.0,
        0.7685,
        -0.3282,
        -1.6733,
        2.5082,
        1.4358,
        -0.3064,
        0.4721,
        0.0,
    ],
    dtype=np.float64,
)

G1_HOME_LOW_Q16: np.ndarray = np.array(
    [
        0.6836,
        0.5786,
        -0.3484,
        -2.3402,
        -2.3019,
        0.2900,
        -0.3508,
        0.0,
        -0.6836,
        -0.5786,
        0.3484,
        2.3402,
        2.3019,
        -0.2900,
        0.3508,
        0.0,
    ],
    dtype=np.float64,
)

G1_ZERO_Q16: np.ndarray = np.zeros(16, dtype=np.float64)

_ARM_SLICES: tuple[slice, slice] = (slice(0, 7), slice(8, 15))
_GRIPPER_INDICES: tuple[int, int] = (7, 15)
_FOLLOWER_RATIOS: tuple[tuple[str, float], ...] = (
    ("r_inner_knuckle_joint", -1.0),
    ("r_finger_joint", 1.0),
    ("l_knuckle_joint", 1.0),
    ("l_inner_knuckle_joint", 1.0),
    ("l_finger_joint", -1.0),
)


def q16_to_q14(q16: npt.ArrayLike) -> np.ndarray:
    """Convert canonical 16D joint vector to 14D StationServer wire format."""
    q = np.asarray(q16, dtype=np.float64)
    if q.shape != (16,) or not np.all(np.isfinite(q)):
        raise ValueError(f"q16 must be finite with shape (16,), got {q.shape}")
    return np.concatenate([q[0:6], [q[7]], q[8:14], [q[15]]], axis=0).astype(np.float32)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        [
            a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
        ],
        dtype=np.float64,
    )


def _axis_angle_quat(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n <= 0.0 or abs(angle) == 0.0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ax = ax / n
    half = 0.5 * float(angle)
    s = math.sin(half)
    return np.array([math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64)


class G1ArmIK7DoF:
    """Isolated dual-arm 7-DoF Mink+DAQP IK solver with locked leg/head joints."""

    def __init__(
        self,
        xml_path: str | Path = DEFAULT_G1_XML,
        leg_q: npt.ArrayLike = DEFAULT_LEG_Q,
        head_q: npt.ArrayLike = DEFAULT_HEAD_Q,
        delta_t: npt.ArrayLike = DELTA_T_DEFAULT,
        control_dt: float = 1.0 / 30.0,
        elbow_margin: float = 0.25,
        max_evaluations: int = 24,
        position_cost: float = 2.0,
        orientation_cost: float = 1.0,
        continuity_cost: float | None = None,
                posture_cost: float = 0.02,
        solver_damping: float = 2e-2,
        home_q16: npt.ArrayLike = G1_HOME_Q16,
    ) -> None:
        self.xml_path = Path(xml_path)
        if not self.xml_path.exists():
            raise FileNotFoundError(f"G1 MJCF file not found: {self.xml_path}")

        self.leg_q = np.asarray(leg_q, dtype=np.float64).copy()
        self.head_q = np.asarray(head_q, dtype=np.float64).copy()
        self.delta_t = np.asarray(delta_t, dtype=np.float64).copy()
        if self.leg_q.shape != (5,) or not np.all(np.isfinite(self.leg_q)):
            raise ValueError(f"leg_q must be finite with shape (5,), got {self.leg_q.shape}")
        if self.head_q.shape != (2,) or not np.all(np.isfinite(self.head_q)):
            raise ValueError(f"head_q must be finite with shape (2,), got {self.head_q.shape}")
        if self.delta_t.shape != (3,) or not np.all(np.isfinite(self.delta_t)):
            raise ValueError(f"delta_t must be finite with shape (3,), got {self.delta_t.shape}")

        self.control_dt = float(control_dt)
        if not np.isfinite(self.control_dt) or self.control_dt <= 0.0:
            raise ValueError(f"control_dt must be finite and positive, got {control_dt}")

        self.elbow_margin = abs(float(elbow_margin))
        if not np.isfinite(self.elbow_margin):
            raise ValueError(f"elbow_margin must be finite, got {elbow_margin}")

        if isinstance(max_evaluations, bool) or not isinstance(max_evaluations, int) or max_evaluations < 1:
            raise ValueError(f"max_evaluations must be a positive int, got {max_evaluations}")
        self.max_evaluations = max_evaluations

        self.position_cost = float(position_cost)
        self.orientation_cost = float(orientation_cost)
        self.continuity_cost = (
            0.03 / (30.0 * self.control_dt) if continuity_cost is None else float(continuity_cost)
        )
        self.posture_cost = float(posture_cost)
        self.solver_damping = float(solver_damping)
        for name, val in (
            ("position_cost", self.position_cost),
            ("orientation_cost", self.orientation_cost),
            ("continuity_cost", self.continuity_cost),
            ("posture_cost", self.posture_cost),
            ("solver_damping", self.solver_damping),
        ):
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative, got {val}")

        self._home_q16 = np.asarray(home_q16, dtype=np.float64).copy()
        if self._home_q16.shape != (16,) or not np.all(np.isfinite(self._home_q16)):
            raise ValueError(f"home_q16 must be finite with shape (16,), got {self._home_q16.shape}")

        # Full model for exact FK (encode_q16, tcp_poses, elbow_positions)
        self._fk_lock = threading.RLock()
        self.full_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.full_data = mujoco.MjData(self.full_model)

        self._full_leg_qpos = np.array(
            [self.full_model.jnt_qposadr[self.full_model.joint(n).id] for n in LEG_JOINTS],
            dtype=np.int32,
        )
        self._full_head_qpos = np.array(
            [self.full_model.jnt_qposadr[self.full_model.joint(n).id] for n in HEAD_JOINTS],
            dtype=np.int32,
        )
        self._full_arm_qpos = (
            np.array([self.full_model.jnt_qposadr[self.full_model.joint(n).id] for n in LEFT_ARM_JOINTS], dtype=np.int32),
            np.array([self.full_model.jnt_qposadr[self.full_model.joint(n).id] for n in RIGHT_ARM_JOINTS], dtype=np.int32),
        )
        self._full_grip_qpos = np.array(
            [self.full_model.jnt_qposadr[self.full_model.joint(n).id] for n in GRIPPER_JOINTS],
            dtype=np.int32,
        )
        self._full_follower_qpos: tuple[list[tuple[int, float]], list[tuple[int, float]]] = (
            [
                (int(self.full_model.jnt_qposadr[self.full_model.joint(f"left_gripper_{sfx}").id]), ratio)
                for sfx, ratio in _FOLLOWER_RATIOS
            ],
            [
                (int(self.full_model.jnt_qposadr[self.full_model.joint(f"right_gripper_{sfx}").id]), ratio)
                for sfx, ratio in _FOLLOWER_RATIOS
            ],
        )
        self._full_tcp_body_ids = (
            int(self.full_model.body("left_gripper_tcp_link").id),
            int(self.full_model.body("right_gripper_tcp_link").id),
        )
        self._full_elbow_body_ids = (
            int(self.full_model.body("left_arm_link4").id),
            int(self.full_model.body("right_arm_link4").id),
        )

        self._finger_meshes = []
        for side in ("left", "right"):
            meshes = []
            for geom in range(self.full_model.ngeom):
                name = self.full_model.geom(geom).name
                if name.startswith(side + "_gripper_") and "finger" in name and "collision" in name:
                    mesh = self.full_model.geom_dataid[geom]
                    if mesh < 0:
                        raise ValueError(f"Unsupported finger collision geom {name}")
                    start = self.full_model.mesh_vertadr[mesh]
                    count = self.full_model.mesh_vertnum[mesh]
                    meshes.append((geom, self.full_model.mesh_vert[start:start + count].astype(np.float64)))
            if not meshes:
                raise ValueError(f"Missing {side} finger collision meshes")
            self._finger_meshes.append(meshes)

        self._arm_names = ("left", "right")
        self._tcp_names = ("left_gripper_tcp_link", "right_gripper_tcp_link")
        self._grasp_site_names = ("left_grasp_site", "right_grasp_site")
        self._rebuild_submodels()

    def _rebuild_submodels(self) -> None:
        """Build isolated nv=7 arm submodels and Mink task stacks from current leg/head pose."""
        self.arm_models: tuple[mujoco.MjModel, mujoco.MjModel] = (
            self._build_arm_submodel("left"),
            self._build_arm_submodel("right"),
        )
        self._configs: list[mink.Configuration] = []
        self._frame_tasks: list[mink.FrameTask] = []
        self._continuity_tasks: list[mink.PostureTask] = []
        self._posture_tasks: list[mink.PostureTask] = []
        self._limits: list[list[mink.Limit]] = []
        self._arm_bounds: list[np.ndarray] = []

        for arm_idx, (_side, model, arm_slice) in enumerate(zip(self._arm_names, self.arm_models, _ARM_SLICES)):
            bounds = model.jnt_range.copy().astype(np.float64)
            self._arm_bounds.append(bounds)
            cfg = mink.Configuration(model)
            home_arm = np.clip(self._home_q16[arm_slice], bounds[:, 0], bounds[:, 1])
            cfg.update(home_arm)
            ft = mink.FrameTask(
                frame_name=self._grasp_site_names[arm_idx],
                frame_type="site",
                position_cost=self.position_cost,
                orientation_cost=self.orientation_cost,
                lm_damping=1.0,
            )
            ct = mink.PostureTask(model, cost=self.continuity_cost)
            ct.set_target(home_arm)
            pt = mink.PostureTask(model, cost=self.posture_cost)
            pt.set_target(home_arm)
            lim = mink.ConfigurationLimit(model)
            self._configs.append(cfg)
            self._frame_tasks.append(ft)
            self._continuity_tasks.append(ct)
            self._posture_tasks.append(pt)
            self._limits.append([lim])

        self._bounds16 = np.empty((16, 2), dtype=np.float64)
        self._bounds16[0:7] = self._arm_bounds[0]
        self._bounds16[7] = [0.0, 1.0]
        self._bounds16[8:15] = self._arm_bounds[1]
        self._bounds16[15] = [0.0, 1.0]

        # Initialize full_data at home
        self._sync_full_data(self._home_q16)

    def update_base_pose(
        self,
        leg_q: npt.ArrayLike,
        head_q: npt.ArrayLike,
        *,
        delta_t: npt.ArrayLike | None = None,
        home_q16: npt.ArrayLike | None = None,
    ) -> None:
        """Update baked leg/head angles (e.g. after raising torso) and rebuild IK submodels."""
        leg_arr = np.asarray(leg_q, dtype=np.float64)
        head_arr = np.asarray(head_q, dtype=np.float64)
        if leg_arr.shape != (5,) or not np.all(np.isfinite(leg_arr)):
            raise ValueError(f"leg_q must be finite with shape (5,), got {leg_arr.shape}")
        if head_arr.shape != (2,) or not np.all(np.isfinite(head_arr)):
            raise ValueError(f"head_q must be finite with shape (2,), got {head_arr.shape}")
        dt_arr = self.delta_t if delta_t is None else np.asarray(delta_t, dtype=np.float64)
        if dt_arr.shape != (3,) or not np.all(np.isfinite(dt_arr)):
            raise ValueError(f"delta_t must be finite with shape (3,), got {dt_arr.shape}")
        home_arr = self._home_q16 if home_q16 is None else np.asarray(home_q16, dtype=np.float64)
        if home_arr.shape != (16,) or not np.all(np.isfinite(home_arr)):
            raise ValueError(f"home_q16 must be finite with shape (16,), got {home_arr.shape}")

        with self._fk_lock:
            self.leg_q = leg_arr.copy()
            self.head_q = head_arr.copy()
            self.delta_t = dt_arr.copy()
            self._home_q16 = home_arr.copy()
            self._rebuild_submodels()

    @property
    def bounds16(self) -> np.ndarray:
        """Joint limits (16, 2) including tightened elbow bounds and [0, 1] grippers."""
        return self._bounds16.copy()

    def _build_arm_submodel(self, side: str) -> mujoco.MjModel:
        spec = mujoco.MjSpec.from_file(str(self.xml_path))
        for eq in list(spec.equalities):
            spec.delete(eq)
        for act in list(spec.actuators):
            spec.delete(act)
        for sens in list(spec.sensors):
            spec.delete(sens)

        baked_map: dict[str, float] = {
            **{name: float(val) for name, val in zip(LEG_JOINTS, self.leg_q)},
            **{name: float(val) for name, val in zip(HEAD_JOINTS, self.head_q)},
        }
        arm_joints = LEFT_ARM_JOINTS if side == "left" else RIGHT_ARM_JOINTS
        keep = set(arm_joints)

        for j in list(spec.joints):
            if j.name in baked_map:
                dq = _axis_angle_quat(np.asarray(j.axis, dtype=np.float64), baked_map[j.name])
                j.parent.quat = _quat_mul(np.asarray(j.parent.quat, dtype=np.float64), dq)
            if j.name not in keep:
                spec.delete(j)

        spec.body(f"{side}_gripper_tcp_link").add_site(
            name=f"{side}_grasp_site",
            pos=T_TCP_TO_GRASP_OFFSET.tolist(),
        )

        model = spec.compile()
        if model.nq != 7 or model.nv != 7:
            raise RuntimeError(f"Expected isolated {side} arm submodel nq=nv=7, got nq={model.nq}, nv={model.nv}")

        # Verify joint order matches LEFT_ARM_JOINTS / RIGHT_ARM_JOINTS
        compiled_names = tuple(model.joint(i).name for i in range(model.njnt))
        if compiled_names != arm_joints:
            raise RuntimeError(f"Unexpected joint ordering in {side} submodel: {compiled_names}")

        # Enforce tightened elbow bounds directly on compiled model jnt_range
        j4_id = int(model.joint(f"{side}_arm_joint4").id)
        if side == "left":
            model.jnt_range[j4_id, 1] = min(float(model.jnt_range[j4_id, 1]), -self.elbow_margin)
        else:
            model.jnt_range[j4_id, 0] = max(float(model.jnt_range[j4_id, 0]), self.elbow_margin)

        if model.jnt_range[j4_id, 0] > model.jnt_range[j4_id, 1]:
            raise ValueError(f"Invalid tightened elbow bounds for {side}_arm_joint4: {model.jnt_range[j4_id]}")
        return model

    def _sync_full_data(
        self,
        q16: npt.ArrayLike,
        *,
        leg_q: npt.ArrayLike | None = None,
        head_q: npt.ArrayLike | None = None,
    ) -> np.ndarray:
        q = np.asarray(q16, dtype=np.float64)
        if q.shape != (16,) or not np.all(np.isfinite(q)):
            raise ValueError(f"q16 must be finite with shape (16,), got {q.shape}")
        eff_leg = self.leg_q if leg_q is None else np.asarray(leg_q, dtype=np.float64)
        eff_head = self.head_q if head_q is None else np.asarray(head_q, dtype=np.float64)
        with self._fk_lock:
            self.full_data.qpos[:] = 0.0
            self.full_data.qpos[self._full_leg_qpos] = eff_leg
            self.full_data.qpos[self._full_head_qpos] = eff_head
            self.full_data.qpos[self._full_arm_qpos[0]] = q[0:7]
            self.full_data.qpos[self._full_arm_qpos[1]] = q[8:15]
            for arm_idx, g_idx in enumerate(_GRIPPER_INDICES):
                q_grip = ora_grip_to_mujoco(float(q[g_idx]))
                self.full_data.qpos[self._full_grip_qpos[arm_idx]] = q_grip
                for adr, ratio in self._full_follower_qpos[arm_idx]:
                    self.full_data.qpos[adr] = ratio * q_grip
            mujoco.mj_kinematics(self.full_model, self.full_data)
        return q

    def tcp_poses(self, q16: npt.ArrayLike) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Compute full-model FK grasp-pad poses ((p_left, r_left), (p_right, r_right)) in base_link frame."""
        with self._fk_lock:
            self._sync_full_data(q16)
            poses: list[tuple[np.ndarray, np.ndarray]] = []
            for body_id in self._full_tcp_body_ids:
                p_tcp = self.full_data.xpos[body_id].copy()
                r_tcp = self.full_data.xmat[body_id].reshape(3, 3).copy()
                p_grasp = p_tcp + r_tcp @ T_TCP_TO_GRASP_OFFSET
                poses.append((p_grasp, r_tcp))
            return poses[0], poses[1]

    def finger_min_z(self, q16: npt.ArrayLike) -> tuple[float, float]:
        """Lowest point of each finger collision mesh at the requested opening."""
        with self._fk_lock:
            self._sync_full_data(q16)
            d = self.full_data
            return tuple(min(float(np.min(vertices @ d.geom_xmat[gid].reshape(3, 3)[2]
                                           + d.geom_xpos[gid, 2]))
                             for gid, vertices in meshes) for meshes in self._finger_meshes)

    def finger_envelopes(self) -> tuple[np.ndarray, np.ndarray]:
        """Collision vertices in each grasp frame over the full gripper stroke.

        WBC and gripper commands are asynchronous. Projecting the hull includes
        partially closed positions even when measured and requested widths agree.
        Only the relative geometry comes from FK, never the SDK table height.
        """
        clouds = [[], []]
        q = G1_HOME_Q16.copy()
        with self._fk_lock:
            d = self.full_data
            for opening in np.linspace(0., 1., 101):
                q[[7, 15]] = opening
                poses = self.tcp_poses(q)
                mujoco.mj_fwdPosition(self.full_model, d)
                for arm, (p, r) in enumerate(poses):
                    for gid, vertices in self._finger_meshes[arm]:
                        world = vertices @ d.geom_xmat[gid].reshape(3, 3).T + d.geom_xpos[gid]
                        clouds[arm].append((world - p) @ r)

        def hull(parts):
            points = np.vstack(parts)
            return points[ConvexHull(points).vertices]

        return hull(clouds[0]), hull(clouds[1])

    def elbow_positions(self, q16: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Compute full-model FK elbow positions (left_arm_link4, right_arm_link4) in base_link frame."""
        with self._fk_lock:
            self._sync_full_data(q16)
            return (
                self.full_data.xpos[self._full_elbow_body_ids[0]].copy(),
                self.full_data.xpos[self._full_elbow_body_ids[1]].copy(),
            )

    def encode_q16(self, q16: npt.ArrayLike) -> np.ndarray:
        """Compute full-model FK at (leg_q, head_q, q16) and encode into YAM-aligned float32[20]."""
        q = np.asarray(q16, dtype=np.float64)
        with self._fk_lock:
            (p_l, r_l), (p_r, r_r) = self.tcp_poses(q)
        return encode_state20(p_l, r_l, float(q[7]), p_r, r_r, float(q[15]), delta_t=self.delta_t)

    def _solve_arm(
        self,
        arm_idx: int,
        p_goal: np.ndarray,
        r_goal: np.ndarray,
        q_seed_arm: np.ndarray,
        *,
        use_continuity: bool = True,
        q_prev_arm: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        cfg = self._configs[arm_idx]
        bounds = self._arm_bounds[arm_idx]
        ft = self._frame_tasks[arm_idx]
        ct = self._continuity_tasks[arm_idx]
        pt = self._posture_tasks[arm_idx]
        limits = self._limits[arm_idx]
        grasp_site_name = self._grasp_site_names[arm_idx]

        q0 = np.clip(np.asarray(q_seed_arm, dtype=np.float64), bounds[:, 0], bounds[:, 1])
        cfg.update(q0)

        target_se3 = mink.SE3.from_rotation_and_translation(
            rotation=mink.SO3.from_matrix(r_goal),
            translation=p_goal,
        )
        ft.set_target(target_se3)
        if use_continuity and q_prev_arm is not None:
            q_prev_clipped = np.clip(np.asarray(q_prev_arm, dtype=np.float64), bounds[:, 0], bounds[:, 1])
            q_cont = np.clip(q0 + 0.5 * (q0 - q_prev_clipped), bounds[:, 0], bounds[:, 1])
            ct.set_target(q_cont)
        else:
            ct.set_target(q0)
        tasks = (ft, ct, pt) if (use_continuity and self.continuity_cost > 0.0) else (ft, pt)

        best_q = cfg.q.copy()
        best_err = float(np.linalg.norm(ft.compute_error(cfg)))
        prev_err = best_err
        evaluations = 0

        for ev in range(1, self.max_evaluations + 1):
            evaluations = ev
            if best_err <= 1e-4:
                break
            try:
                vel = mink.solve_ik(
                    cfg,
                    tasks,
                    dt=1.0,
                    solver="daqp",
                    damping=self.solver_damping,
                    limits=limits,
                    safety_break=False,
                )
            except mink.NoSolutionFound:
                break
            if not np.all(np.isfinite(vel)):
                break
            cfg.integrate_inplace(vel, dt=1.0)
            q_cand = np.clip(cfg.q, bounds[:, 0], bounds[:, 1])
            if not np.all(np.isfinite(q_cand)):
                break
            cfg.update(q_cand)
            err = float(np.linalg.norm(ft.compute_error(cfg)))
            if not np.isfinite(err):
                break
            if err < best_err:
                best_err = err
                best_q = q_cand.copy()
            if best_err <= 1e-4 or (ev >= 2 and abs(prev_err - err) < 1e-6) or float(np.linalg.norm(vel)) <= 1e-8:
                break
            prev_err = err

        cfg.update(best_q)
        err_vec = ft.compute_error(cfg)
        sol_se3 = cfg.get_transform_frame_to_world(grasp_site_name, "site")
        pos_err = float(np.linalg.norm(sol_se3.translation() - p_goal))
        rot_err = float(np.linalg.norm(err_vec[3:]))
        converged = bool(pos_err < 2e-3 and rot_err < 2e-2)
        return best_q, {
            "pos_err_m": pos_err,
            "rot_err_rad": rot_err,
            "pose_error": float(np.linalg.norm(err_vec)),
            "evaluations": evaluations,
            "converged": converged,
        }

    def _solve_position_priority(self, arm_idx, p_goal, r_goal, seed, previous):
        """Keep XYZ as an equality constraint and minimize orientation and posture error."""
        model = self.arm_models[arm_idx]
        data = mujoco.MjData(model)
        site = model.site(self._grasp_site_names[arm_idx]).id
        bounds = self._arm_bounds[arm_idx]
        # Preserve the local IK branch. Starting at an existing limit is allowed
        # to move inward, while the solution retains a small reserve.
        lower = np.maximum(bounds[:, 0] + .01, seed - .12)
        upper = np.minimum(bounds[:, 1] - .01, seed + .12)
        guide = seed if previous is None else seed + .5 * (seed - previous)
        home = self._home_q16[_ARM_SLICES[arm_idx]]
        def fk(q):
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            return data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
        def pos(q):
            return fk(q)[0] - p_goal
        def jac(q):
            fk(q)
            jacp = np.zeros((3, 7))
            mujoco.mj_comPos(model, data)
            mujoco.mj_jacSite(model, data, jacp, None, site)
            return jacp
        def objective(q):
            _, r = fk(q)
            angle = Rotation.from_matrix(r.T @ r_goal).magnitude()
            return angle**2 + .0009*np.sum((q-guide)**2) + .0004*np.sum((q-home)**2)
        result = minimize(objective, np.clip(seed, lower, upper), method="SLSQP",
                          bounds=list(zip(lower, upper)),
                          constraints=[{"type": "eq", "fun": pos, "jac": jac}],
                          options={"maxiter": 70, "ftol": 1e-9})
        p, r = fk(result.x)
        pos_error = float(np.linalg.norm(p-p_goal))
        rot_error = float(Rotation.from_matrix(r.T @ r_goal).magnitude())
        return result.x, {"pos_err_m": pos_error, "rot_err_rad": rot_error,
                          "evaluations": int(result.nit), "converged": bool(result.success and pos_error < .002
                          and rot_error <= math.radians(12)), "position_priority": True}

    def solve_poses(
        self,
        p_left: npt.ArrayLike,
        r_left: npt.ArrayLike,
        p_right: npt.ArrayLike,
        r_right: npt.ArrayLike,
        seed16: npt.ArrayLike = G1_HOME_Q16,
        *,
        use_continuity: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Solve single absolute dual-arm TCP pose in G1 base_link frame."""
        seed = np.asarray(seed16, dtype=np.float64)
        if seed.shape != (16,) or not np.all(np.isfinite(seed)):
            raise ValueError(f"seed16 must be finite with shape (16,), got {seed.shape}")
        p_l = np.asarray(p_left, dtype=np.float64)
        r_l = np.asarray(r_left, dtype=np.float64)
        p_r = np.asarray(p_right, dtype=np.float64)
        r_r = np.asarray(r_right, dtype=np.float64)
        if p_l.shape != (3,) or p_r.shape != (3,) or r_l.shape != (3, 3) or r_r.shape != (3, 3):
            raise ValueError("Positions must have shape (3,) and rotations (3, 3)")

        q_out = np.clip(seed.copy(), self._bounds16[:, 0], self._bounds16[:, 1])
        q_l, diag_l = self._solve_arm(0, p_l, r_l, q_out[0:7], use_continuity=use_continuity)
        q_r, diag_r = self._solve_arm(1, p_r, r_r, q_out[8:15], use_continuity=use_continuity)
        q_out[0:7] = q_l
        q_out[8:15] = q_r
        metrics = {
            "max_pos_err_m": max(diag_l["pos_err_m"], diag_r["pos_err_m"]),
            "max_rot_err_rad": max(diag_l["rot_err_rad"], diag_r["rot_err_rad"]),
            "evaluations": max(diag_l["evaluations"], diag_r["evaluations"]),
            "converged": bool(diag_l["converged"] and diag_r["converged"]),
            "left": diag_l,
            "right": diag_r,
        }
        return q_out, metrics

    def plan(
        self,
        actions: npt.ArrayLike,
        anchor20: npt.ArrayLike,
        seed16: npt.ArrayLike,
        previous16: npt.ArrayLike | None = None,
        *, position_priority: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Plan (H, 16) joint knots for an anchored 20D REL_EEF_ROT6D action chunk."""
        chunk = np.asarray(actions, dtype=np.float64)
        seed = np.asarray(seed16, dtype=np.float64)
        if seed.shape != (16,) or not np.all(np.isfinite(seed)):
            raise ValueError(f"seed16 must be finite with shape (16,), got {seed.shape}")
        if previous16 is not None:
            prev = np.asarray(previous16, dtype=np.float64)
            if prev.shape != (16,) or not np.all(np.isfinite(prev)):
                raise ValueError(f"previous16 must be finite with shape (16,), got {prev.shape}")

        goals = decode_action_chunk(chunk, anchor20, delta_t=self.delta_t)
        if chunk.shape[0] == 5:
            stationary = stationary_arm_mask(chunk)
        else:
            stationary = stationary_arm_mask_variable(chunk)

        h = len(goals)
        knots = np.empty((h, 16), dtype=np.float64)
        q_seed = np.clip(seed.copy(), self._bounds16[:, 0], self._bounds16[:, 1])
        q_prev = None if previous16 is None else np.clip(prev.copy(), self._bounds16[:, 0], self._bounds16[:, 1])

        max_pos_err = 0.0
        max_rot_err = 0.0
        total_evals = 0
        all_converged = True
        last_diags: list[dict[str, Any]] = []
        row_diagnostics = []
        fallback_count = 0

        for row_idx, ((p_l, r_l, g_l), (p_r, r_r, g_r)) in enumerate(goals):
            q_prev_l = None if q_prev is None else q_prev[0:7]
            q_prev_r = None if q_prev is None else q_prev[8:15]
            q_l, diag_l = self._solve_arm(0, p_l, r_l, q_seed[0:7], use_continuity=True, q_prev_arm=q_prev_l)
            q_r, diag_r = self._solve_arm(1, p_r, r_r, q_seed[8:15], use_continuity=True, q_prev_arm=q_prev_r)
            if position_priority:
                for arm_idx, pos, rot, arm_seed, arm_prev, candidate, diag in (
                    (0, p_l, r_l, q_seed[:7], q_prev_l, q_l, diag_l),
                    (1, p_r, r_r, q_seed[8:15], q_prev_r, q_r, diag_r),
                ):
                    bounds = self._arm_bounds[arm_idx]
                    near_limit = np.min(np.abs(candidate[:, None] - bounds)) < .08
                    if not diag["converged"] or near_limit:
                        candidate, diag = self._solve_position_priority(arm_idx, pos, rot, arm_seed, arm_prev)
                        fallback_count += 1
                    if arm_idx == 0:
                        q_l, diag_l = candidate, diag
                    else:
                        q_r, diag_r = candidate, diag
            row_diagnostics.append([diag_l, diag_r])
            knots[row_idx, 0:7] = q_l
            knots[row_idx, 7] = g_l
            knots[row_idx, 8:15] = q_r
            knots[row_idx, 15] = g_r
            q_prev = q_seed.copy()
            q_seed = knots[row_idx].copy()

            max_pos_err = max(max_pos_err, diag_l["pos_err_m"], diag_r["pos_err_m"])
            max_rot_err = max(max_rot_err, diag_l["rot_err_rad"], diag_r["rot_err_rad"])
            total_evals += diag_l["evaluations"] + diag_r["evaluations"]
            all_converged = all_converged and diag_l["converged"] and diag_r["converged"]
            if row_idx == h - 1:
                last_diags = [diag_l, diag_r]

        metrics: dict[str, Any] = {
            "max_pos_err_m": float(max_pos_err),
            "max_rot_err_rad": float(max_rot_err),
            "evaluations": int(total_evals),
            "converged": bool(all_converged),
            "last_row": last_diags,
            "rows": row_diagnostics,
            "position_priority_count": fallback_count,
        }
        return knots, stationary, metrics


class QuinticRamp:
    """Minimum-jerk quintic joint trajectory 10*tau^3 - 15*tau^4 + 6*tau^5 over 16 DOFs."""

    def __init__(
        self,
        start16: npt.ArrayLike,
        target16: npt.ArrayLike,
        duration_s: float = 3.0,
        start_time: float = 0.0,
    ) -> None:
        self.start = np.asarray(start16, dtype=np.float64).copy()
        self.target = np.asarray(target16, dtype=np.float64).copy()
        if self.start.shape != (16,) or not np.all(np.isfinite(self.start)):
            raise ValueError(f"start16 must be finite with shape (16,), got {self.start.shape}")
        if self.target.shape != (16,) or not np.all(np.isfinite(self.target)):
            raise ValueError(f"target16 must be finite with shape (16,), got {self.target.shape}")
        self.duration_s = float(duration_s)
        self.start_time = float(start_time)
        if not np.isfinite(self.duration_s) or self.duration_s <= 0.0:
            raise ValueError(f"duration_s must be finite and positive, got {duration_s}")
        if not np.isfinite(self.start_time):
            raise ValueError(f"start_time must be finite, got {start_time}")

    @property
    def duration(self) -> float:
        return self.duration_s

    def sample(self, now: float) -> tuple[np.ndarray, bool]:
        t = float(now)
        if not np.isfinite(t):
            raise ValueError(f"sample time must be finite, got {now}")
        tau = (t - self.start_time) / self.duration_s
        if tau >= 1.0:
            return self.target.copy(), True
        if tau <= 0.0:
            return self.start.copy(), False
        blend = (tau**3) * (10.0 + tau * (-15.0 + 6.0 * tau))
        return self.start + blend * (self.target - self.start), False


def _rest_ramp_duration(start16: np.ndarray, target16: np.ndarray, control_dt: float, speed: float) -> float:
    diff = np.abs(target16 - start16)
    arm_max = float(max(np.max(diff[0:7]), np.max(diff[8:15])))
    grip_max = float(max(diff[7], diff[15]))
    return max(
        control_dt / speed,
        1.875 * arm_max / (6.0 * speed),
        math.sqrt((10.0 / math.sqrt(3.0)) * arm_max / (60.0 * (speed**2))),
        1.875 * grip_max / (2.0 * speed),
    )


class _StopState:
    """7-DoF stationary-arm smooth stop matching yamctl.c StationaryTargetPlayback."""

    def __init__(
        self,
        start: np.ndarray,
        velocity: np.ndarray,
        duration: float,
        start_time: float,
        bounds: np.ndarray,
    ) -> None:
        if not np.all(np.isfinite(start)) or not np.all(np.isfinite(velocity)):
            raise ValueError("Stationary playback start/velocity must be finite")
        if np.any(np.isnan(bounds)) or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError("Stationary playback bounds are invalid")
        if np.any(start < bounds[:, 0]) or np.any(start > bounds[:, 1]):
            raise ValueError("Stationary playback start outside joint bounds")
        if not np.isfinite(duration) or duration <= 0.0 or not np.isfinite(start_time):
            raise ValueError("Stationary playback duration/start_time invalid")

        self.start = start.copy()
        self.target = start.copy()
        self.velocity = velocity.copy()
        self.bounds = bounds.copy()
        self.start_time = float(start_time)
        self.jd = np.full(7, float(duration), dtype=np.float64)
        for i in range(7):
            v = self.velocity[i]
            if v != 0.0:
                room = (self.bounds[i, 1] - self.start[i]) if v > 0.0 else (self.start[i] - self.bounds[i, 0])
                t = (room / abs(v)) * (81.0 / 16.0)
                self.jd[i] = min(duration, t)
            if self.jd[i] == 0.0:
                self.velocity[i] = 0.0
        self.duration = float(np.max(self.jd))

    def state(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        if now >= self.start_time + self.duration:
            return self.target.copy(), np.zeros(7, dtype=np.float64)
        u = np.where(self.jd > 0.0, (now - self.start_time) / self.jd, 1.0)
        u = np.clip(u, 0.0, 1.0)
        rem = 1.0 - u
        q = self.start + self.velocity * self.jd * u * (rem**3) * (1.0 + 3.0 * u)
        v = self.velocity * (rem**2) * (1.0 + 2.0 * u - 15.0 * (u**2))
        q = np.clip(q, self.bounds[:, 0], self.bounds[:, 1])
        return q, v


@dataclass
class _QueuedChunk:
    identity: float
    targets: np.ndarray
    ready_at: float
    arms: tuple[bool, bool]


class FOHChunkPlayer:
    """16-DoF first-order-hold chunk player mirroring ``ora.robot.yamctl.LinearChunkPlayback``."""

    _NJ = 16
    _MAXR = 64

    def __init__(
        self,
        period: float,
        bounds16: npt.ArrayLike,
        start16: npt.ArrayLike,
        now: float,
        *,
        recovery: bool = False,
        speed: float = 1.0,
        extrapolate: bool = True,
    ) -> None:
        self.period = float(period)
        self.extrapolate = extrapolate
        self.speed = float(speed)
        if not np.isfinite(self.speed) or not (0.25 <= self.speed <= 1.0):
            raise ValueError(f"FOH speed must be between 0.25 and 1.0, got {speed}")
        if not np.isfinite(self.period) or self.period <= 0.0:
            raise ValueError(f"FOH period must be finite and positive, got {period}")

        bounds = np.asarray(bounds16, dtype=np.float64)
        if bounds.shape != (self._NJ, 2) or np.any(np.isnan(bounds)) or np.any(bounds[:, 0] > bounds[:, 1]):
            raise ValueError(f"FOH bounds16 must have ordered shape (16, 2), got {bounds.shape}")
        self.bounds = bounds.copy()

        start = np.asarray(start16, dtype=np.float64)
        t_now = float(now)
        if start.shape != (self._NJ,) or not np.all(np.isfinite(start)) or not np.isfinite(t_now):
            raise ValueError("FOH initial state and time must be finite")

        self._position = np.clip(start.copy(), self.bounds[:, 0], self.bounds[:, 1])
        self._queue: list[_QueuedChunk] = []
        self._active: _QueuedChunk | None = None
        self._ramp: QuinticRamp | None = None
        self._stops: list[_StopState | None] = [None, None]
        self._row = 0
        self._extrapolating = False
        self._connected = False
        self._underflows = 0
        self._started_once = bool(recovery)
        self._paused = False
        self._deadline: float | None = None
        self._seg_a: np.ndarray | None = None
        self._seg_b: np.ndarray | None = None
        self._seg_t = 0.0
        self._seg_end = 0.0
        self._rec_a: np.ndarray | None = None
        self._rec_b: np.ndarray | None = None
        self._rec_t = 0.0
        self._last_identity = -math.inf
        self._last_time = t_now
        self.events: list[tuple[float, int, int, float]] = []

    @property
    def active_identity(self) -> float | None:
        return None if self._active is None else self._active.identity

    @property
    def nq(self) -> int:
        return len(self._queue)

    @property
    def underflows(self) -> int:
        return self._underflows

    @property
    def started_once(self) -> bool:
        return self._started_once

    @property
    def last_time(self) -> float:
        return self._last_time

    @property
    def last_identity(self) -> float:
        return self._last_identity

    @property
    def position(self) -> np.ndarray:
        return self._position.copy()

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def extrapolating(self) -> bool:
        return self._extrapolating

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def row(self) -> int:
        return self._row

    @property
    def active_rows(self) -> int:
        return 0 if self._active is None else int(self._active.targets.shape[0])

    def pause(self) -> None:
        self._paused = True

    def resume(self, now: float) -> None:
        if not self._paused:
            return
        t_now = float(now)
        if not np.isfinite(t_now) or t_now < self._last_time:
            raise ValueError("FOH resume time must be finite and monotonic")
        shift = t_now - self._last_time
        if self._deadline is not None:
            self._deadline += shift
        if self._seg_a is not None:
            self._seg_t += shift
            self._seg_end += shift
        if self._rec_a is not None:
            self._rec_t += shift
        if self._ramp is not None:
            self._ramp.start_time += shift
        for st in self._stops:
            if st is not None:
                st.start_time += shift
        for q in self._queue:
            q.ready_at += shift
        self._last_time = t_now
        self._paused = False

    def enqueue(
        self,
        identity: float,
        targets16: npt.ArrayLike,
        ready_at: float,
        *,
        stationary_arms: Sequence[bool] = (False, False),
    ) -> None:
        ident = float(identity)
        if not np.isfinite(ident) or ident <= self._last_identity:
            raise ValueError(f"FOH chunk identities must increase (got {identity} <= {self._last_identity})")

        t = np.asarray(targets16, dtype=np.float64)
        if t.ndim != 2 or t.shape[1] != self._NJ or t.shape[0] < 2 or t.shape[0] > self._MAXR or not np.all(np.isfinite(t)):
            raise ValueError(f"FOH requires finite (H, 16) joint targets with 2 <= H <= {self._MAXR}, got {t.shape}")

        r_at = float(ready_at)
        if not np.isfinite(r_at):
            raise ValueError(f"FOH readiness time must be finite, got {ready_at}")

        if np.any(t < self.bounds[:, 0] - 1e-9) or np.any(t > self.bounds[:, 1] + 1e-9):
            raise ValueError("FOH endpoint outside joint limits")

        max_q = 2 if self._paused else 1
        if len(self._queue) >= max_q:
            raise ValueError("FOH lookahead queue overflow")

        arms = np.asarray(stationary_arms, dtype=np.bool_)
        if arms.shape != (2,):
            raise ValueError("stationary_arms must have shape (2,)")
        if bool(arms[0]) and bool(arms[1]):
            raise ValueError("stationary_arms can hold at most one arm")

        self._queue.append(
            _QueuedChunk(
                identity=ident,
                targets=t.copy(),
                ready_at=r_at,
                arms=(bool(arms[0]), bool(arms[1])),
            )
        )
        self._last_identity = ident

    def _reference_state(self, now: float) -> tuple[np.ndarray, np.ndarray]:
        pos = self._position.copy()
        vel = np.zeros(self._NJ, dtype=np.float64)
        if self._seg_a is not None and self._seg_b is not None:
            duration = self._seg_end - self._seg_t
            f = float(np.clip((now - self._seg_t) / duration, 0.0, 1.0)) if duration > 0.0 else 1.0
            raw = self._seg_a + f * (self._seg_b - self._seg_a)
            pos = np.clip(raw, self.bounds[:, 0], self.bounds[:, 1])
            if now <= self._seg_end and duration > 0.0:
                in_bounds = (raw >= self.bounds[:, 0]) & (raw <= self.bounds[:, 1])
                vel = np.where(in_bounds, (self._seg_b - self._seg_a) / duration, 0.0)
        for arm_idx, arm_slice in enumerate(_ARM_SLICES):
            st = self._stops[arm_idx]
            if st is not None:
                pos[arm_slice], vel[arm_slice] = st.state(now)
        return pos, vel

    def _arm_modes(self, arms: tuple[bool, bool], now: float) -> tuple[np.ndarray, tuple[bool, bool]]:
        pos, vel = self._reference_state(now)
        released = [False, False]
        for arm_idx, arm_slice in enumerate(_ARM_SLICES):
            if arms[arm_idx] and self._stops[arm_idx] is None:
                self._stops[arm_idx] = _StopState(
                    pos[arm_slice],
                    vel[arm_slice],
                    2.0 * self.period,
                    now,
                    self.bounds[arm_slice],
                )
            elif not arms[arm_idx] and self._stops[arm_idx] is not None:
                self._stops[arm_idx] = None
                released[arm_idx] = True
        return pos, (released[0], released[1])

    def _select_segment(self, t0: float) -> None:
        assert self._active is not None
        assert self._deadline is not None
        c = self._active
        arms = c.arms
        start = c.targets[self._row].copy()
        self._extrapolating = False
        self._connected = False
        if self._row + 1 < c.targets.shape[0]:
            end = c.targets[self._row + 1].copy()
        elif self._queue and self._queue[0].ready_at <= t0:
            end = self._queue[0].targets[0].copy()
            arms = self._queue[0].arms
            self._connected = True
        else:
            prev_row = c.targets[self._row - 1]
            end = start + (start - prev_row) if self.extrapolate else start.copy()
            self._extrapolating = True
            self._underflows += 1

        pos, released = self._arm_modes(arms, t0)
        for arm_idx, arm_slice in enumerate(_ARM_SLICES):
            if released[arm_idx]:
                start[arm_slice] = pos[arm_slice]
        self._seg_a = start
        self._seg_b = end
        self._seg_t = t0
        self._seg_end = self._deadline

    def _start_chunk(self, now: float) -> None:
        self._started_once = True
        self._active = self._queue.pop(0)
        self._row = 0
        self._deadline = now + self.period
        self.events.append((self._active.identity, 0, int(self._active.targets.shape[0]), now))
        self._select_segment(now)

    def _accept_late(self, now: float) -> None:
        if not self._extrapolating or not self._queue or self._queue[0].ready_at > now:
            return
        assert self._deadline is not None
        if now >= self._deadline:
            return
        assert self._seg_a is not None and self._seg_b is not None
        f = (now - self._seg_t) / (self._deadline - self._seg_t)
        pos = np.clip(self._seg_a + f * (self._seg_b - self._seg_a), self.bounds[:, 0], self.bounds[:, 1])
        actual, released = self._arm_modes(self._queue[0].arms, now)
        for arm_idx, arm_slice in enumerate(_ARM_SLICES):
            if released[arm_idx]:
                pos[arm_slice] = actual[arm_slice]
        self._seg_a = pos
        self._seg_b = self._queue[0].targets[0].copy()
        self._seg_t = now
        self._seg_end = self._deadline
        self._extrapolating = False
        self._connected = True

    def _sample_active(self, now: float) -> None:
        if self._active is None:
            if not self._queue:
                return
            if self._rec_a is None and self._ramp is None:
                self._arm_modes(self._queue[0].arms, now)
            if self._started_once:
                if self._rec_a is None:
                    self._rec_a = self._position.copy()
                    self._rec_b = self._queue[0].targets[0].copy()
                    self._rec_t = now
                f = float(np.clip((now - self._rec_t) / self.period, 0.0, 1.0))
                assert self._rec_b is not None
                self._position = self._rec_a + f * (self._rec_b - self._rec_a)
                if now < self._rec_t + self.period:
                    return
                t_start = self._rec_t + self.period
                self._rec_a = None
                self._rec_b = None
                self._start_chunk(t_start)
            else:
                if self._ramp is None:
                    target0 = self._queue[0].targets[0].copy()
                    dur = _rest_ramp_duration(self._position, target0, self.period * self.speed, self.speed)
                    self._ramp = QuinticRamp(self._position, target0, duration_s=dur, start_time=now)
                pos, finished = self._ramp.sample(now)
                self._position = pos
                if not finished:
                    return
                self._ramp = None
                self._start_chunk(now)

        assert self._active is not None
        assert self._deadline is not None
        while now >= self._deadline:
            boundary = self._deadline
            assert self._seg_b is not None
            self._position = np.clip(self._seg_b, self.bounds[:, 0], self.bounds[:, 1])
            self._row += 1
            n_rows = int(self._active.targets.shape[0])
            self.events.append((self._active.identity, self._row, n_rows, boundary))
            if self._row == n_rows:
                crossed = self._connected
                self._active = None
                self._seg_a = None
                self._seg_b = None
                self._deadline = None
                if not crossed:
                    return
                self._start_chunk(boundary)
            else:
                self._deadline = boundary + self.period
                self._select_segment(boundary)

        self._accept_late(now)
        assert self._seg_a is not None and self._seg_b is not None and self._deadline is not None
        f = float(np.clip((now - self._seg_t) / (self._deadline - self._seg_t), 0.0, 1.0))
        self._position = np.clip(
            self._seg_a + f * (self._seg_b - self._seg_a),
            self.bounds[:, 0],
            self.bounds[:, 1],
        )

    def gate(self, now: float) -> int:
        """Lockstep world gate matching ``Ora/ora/robot/yamctl.c`` ``yc_pb_gate``.

        Returns 0 to step, 1 when idle (no queued or active chunk), or 2 to stall
        when sampling at ``now`` reaches the final knot without a queued successor.
        """
        t_now = float(now)
        if not np.isfinite(t_now):
            raise ValueError(f"FOH gate time must be finite, got {now}")
        if self._queue:
            return 0
        if self._active is None:
            return 1
        assert self._deadline is not None
        if t_now < self._deadline:
            return 0
        steps = int(math.floor((t_now - self._deadline) / self.period))
        proj_row = self._row + steps + 1
        return 2 if proj_row >= self._active.targets.shape[0] - 1 else 0

    def sample(self, now: float) -> np.ndarray:
        """Sample FOH-interpolated 16D joint command at monotonic wall time ``now``."""
        t_now = float(now)
        if not self._paused:
            if not np.isfinite(t_now) or t_now < self._last_time:
                raise ValueError(f"FOH sampling time must be finite and monotonic ({t_now} < {self._last_time})")
            self._last_time = t_now
            self._sample_active(t_now)
            for arm_idx, arm_slice in enumerate(_ARM_SLICES):
                st = self._stops[arm_idx]
                if st is not None:
                    self._position[arm_slice], _ = st.state(t_now)
        return np.clip(self._position, self.bounds[:, 0], self.bounds[:, 1])
