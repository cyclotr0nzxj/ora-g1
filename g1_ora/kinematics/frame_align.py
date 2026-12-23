"""Coordinate frame alignment, Rot6D math, 20D state/action encoding, and gripper mappings."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

DELTA_T_DEFAULT: np.ndarray = np.array([-0.10, 0.0, 0.06], dtype=np.float64)

R_G1_TCP_FROM_YAM_GRASP: np.ndarray = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

T_MOUNT_TO_TCP_OFFSET: np.ndarray = np.array([0.14646, 0.0, 0.0], dtype=np.float64)
T_TCP_TO_GRASP_OFFSET: np.ndarray = np.array([0.026, 0.0, 0.0], dtype=np.float64)
T_MOUNT_TO_GRASP_OFFSET = T_MOUNT_TO_TCP_OFFSET + T_TCP_TO_GRASP_OFFSET

MJ_GRIP_OPEN: float = 0.85
MJ_GRIP_CLOSED: float = 1.703
SDK_GRIP_WIDTH_MAX: float = 0.085

_COLLINEAR_EPS: float = 1e-12


def rotmat_to_rot6d(mat: npt.ArrayLike) -> np.ndarray:
    """Convert rotation matrix (..., 3, 3) to 6D rotation [col0, col1] (..., 6)."""
    m = np.asarray(mat, dtype=np.float64)
    if m.shape[-2:] != (3, 3):
        raise ValueError(f"Expected shape (..., 3, 3), got {m.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError("Rotation matrix must contain only finite values")
    col0 = m[..., :, 0]
    col1 = m[..., :, 1]
    return np.concatenate([col0, col1], axis=-1)


def rot6d_to_rotmat(rot6d: npt.ArrayLike) -> np.ndarray:
    """Convert 6D rotation (..., 6) to proper SO(3) rotation matrix (..., 3, 3).

    Uses Gram-Schmidt orthogonalization matching ``Ora/ora/utils/math_utils.py``
    and raises ``ValueError`` on non-finite, zero-norm, or collinear inputs.
    """
    r6 = np.asarray(rot6d, dtype=np.float64)
    if r6.shape[-1] != 6:
        raise ValueError(f"Expected shape (..., 6), got {r6.shape}")
    if not np.all(np.isfinite(r6)):
        raise ValueError("Rot6D input must contain only finite values")

    a1 = r6[..., :3]
    a2 = r6[..., 3:6]

    n1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    if np.any(n1 <= _COLLINEAR_EPS):
        raise ValueError("Rot6D first vector must have a finite, nonzero norm")
    b1 = a1 / n1

    n2 = np.linalg.norm(a2, axis=-1, keepdims=True)
    if np.any(n2 <= _COLLINEAR_EPS):
        raise ValueError("Rot6D second vector must have a finite, nonzero norm")
    a2_unit = a2 / n2

    normal_norm = np.linalg.norm(np.cross(b1, a2_unit), axis=-1)
    if np.any(normal_norm <= _COLLINEAR_EPS):
        raise ValueError("Rot6D columns must be linearly independent (non-collinear)")

    dot = np.sum(b1 * a2, axis=-1, keepdims=True)
    b2 = a2 - dot * b1
    b2_norm = np.linalg.norm(b2, axis=-1, keepdims=True)
    if np.any(b2_norm <= _COLLINEAR_EPS):
        raise ValueError("Rot6D columns must be linearly independent (non-collinear)")
    b2 = b2 / b2_norm
    b3 = np.cross(b1, b2)

    return np.stack([b1, b2, b3], axis=-1)


def ora_grip_to_mujoco(g_ora: float) -> float:
    """Map canonical Ora gripper [0=open, 1=closed] to MuJoCo joint angle [0.85, 1.703] rad."""
    g = float(g_ora)
    if not np.isfinite(g):
        raise ValueError(f"Gripper value must be finite, got {g_ora}")
    clipped = float(np.clip(g, 0.0, 1.0))
    return MJ_GRIP_OPEN + clipped * (MJ_GRIP_CLOSED - MJ_GRIP_OPEN)


def mujoco_grip_to_ora(q_grip: float) -> float:
    """Map MuJoCo gripper joint angle [0.85, 1.703] rad to canonical [0=open, 1=closed]."""
    q = float(q_grip)
    if not np.isfinite(q):
        raise ValueError(f"MuJoCo gripper joint must be finite, got {q_grip}")
    return float(np.clip((q - MJ_GRIP_OPEN) / (MJ_GRIP_CLOSED - MJ_GRIP_OPEN), 0.0, 1.0))


def ora_grip_to_sdk_width(g_ora: float) -> float:
    """Map canonical Ora gripper [0=open, 1=closed] to G1 SDK width [0.085, 0.0] m."""
    g = float(g_ora)
    if not np.isfinite(g):
        raise ValueError(f"Gripper value must be finite, got {g_ora}")
    return float(np.clip((1.0 - float(np.clip(g, 0.0, 1.0))) * SDK_GRIP_WIDTH_MAX, 0.0, SDK_GRIP_WIDTH_MAX))


def sdk_width_to_ora_grip(width_m: float) -> float:
    """Map G1 SDK gripper width [0.085, 0.0] m to canonical [0=open, 1=closed]."""
    w = float(width_m)
    if not np.isfinite(w):
        raise ValueError(f"SDK gripper width must be finite, got {width_m}")
    return float(np.clip(1.0 - w / SDK_GRIP_WIDTH_MAX, 0.0, 1.0))


def wbc_mount_poses(frame: dict[str, Any]) -> np.ndarray:
    """Read both SDK mount poses in the configured WBC command reference frame."""
    poses = frame.get("wbc_poses")
    if not frame.get("feedback_valid", True) or not frame.get("wbc_ready", True) or not isinstance(poses, dict):
        raise ValueError("Track 1 requires valid WBC feedback")
    mounts = np.empty((2, 7), dtype=np.float64)
    for index, key in enumerate(("lee_pose", "ree_pose")):
        pose = np.asarray(poses.get(key), dtype=np.float64)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError(f"Invalid WBC {key}: expected seven finite values")
        norm = float(np.linalg.norm(pose[3:]))
        if not math.isfinite(norm) or norm < 1e-6:
            raise ValueError(f"Invalid WBC {key} quaternion")
        mounts[index] = pose
        mounts[index, 3:] /= norm
    return mounts


def wbc_pose_error(mounts: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Largest translation (m) and shortest rotation (rad) over arms and samples."""
    distance = np.linalg.norm(mounts[..., :3] - target[..., :3], axis=-1)
    dots = np.sum(mounts[..., 3:] * target[..., 3:], axis=-1)
    angle = 2 * np.arccos(np.clip(np.abs(dots), 0., 1.))
    return float(distance.max()), float(angle.max())


def tcp_pose_to_mount_pose(p_tcp: npt.ArrayLike, r_tcp: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Convert *_gripper_tcp_link pose to *_arm_end_effector_mount_link pose."""
    p = np.asarray(p_tcp, dtype=np.float64)
    r = np.asarray(r_tcp, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f"p_tcp must be finite with shape (3,), got {p.shape}")
    if r.shape != (3, 3) or not np.all(np.isfinite(r)):
        raise ValueError(f"r_tcp must be finite with shape (3, 3), got {r.shape}")
    p_mount = p - r @ T_MOUNT_TO_TCP_OFFSET
    return p_mount, r.copy()


def grasp_pose_to_mount_pose(p_grasp: npt.ArrayLike, r_grasp: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Convert offset rubber finger-pad grasp pose to *_arm_end_effector_mount_link pose."""
    p = np.asarray(p_grasp, dtype=np.float64)
    r = np.asarray(r_grasp, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f"p_grasp must be finite with shape (3,), got {p.shape}")
    if r.shape != (3, 3) or not np.all(np.isfinite(r)):
        raise ValueError(f"r_grasp must be finite with shape (3, 3), got {r.shape}")
    p_mount = p - r @ T_MOUNT_TO_GRASP_OFFSET
    return p_mount, r.copy()


def _validate_delta_t(delta_t: npt.ArrayLike) -> np.ndarray:
    dt = np.asarray(delta_t, dtype=np.float64)
    if dt.shape != (3,) or not np.all(np.isfinite(dt)):
        raise ValueError(f"delta_t must be finite with shape (3,), got {dt.shape}")
    return dt


def encode_state20(
    p_left: npt.ArrayLike,
    r_left: npt.ArrayLike,
    g_left_ora: float,
    p_right: npt.ArrayLike,
    r_right: npt.ArrayLike,
    g_right_ora: float,
    delta_t: npt.ArrayLike = DELTA_T_DEFAULT,
) -> np.ndarray:
    """Encode G1 bimanual TCP poses and canonical grippers into YAM-aligned float32[20] state."""
    dt = _validate_delta_t(delta_t)
    parts: list[np.ndarray] = []
    for side, p_in, r_in, g_in in (
        ("left", p_left, r_left, g_left_ora),
        ("right", p_right, r_right, g_right_ora),
    ):
        p = np.asarray(p_in, dtype=np.float64)
        r = np.asarray(r_in, dtype=np.float64)
        g = float(g_in)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError(f"{side} position must be finite with shape (3,), got {p.shape}")
        if r.shape != (3, 3) or not np.all(np.isfinite(r)):
            raise ValueError(f"{side} rotation must be finite with shape (3, 3), got {r.shape}")
        if not np.isfinite(g):
            raise ValueError(f"{side} gripper must be finite, got {g_in}")
        p_yam = p + dt
        r_yam = r @ R_G1_TCP_FROM_YAM_GRASP
        r6d = rotmat_to_rot6d(r_yam)
        parts.append(p_yam)
        parts.append(r6d)
        parts.append(np.array([np.clip(g, 0.0, 1.0)], dtype=np.float64))
    return np.concatenate(parts, axis=0).astype(np.float32)


def decode_action_row(
    action_row: npt.ArrayLike,
    anchor20: npt.ArrayLike,
    delta_t: npt.ArrayLike = DELTA_T_DEFAULT,
) -> tuple[tuple[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray, float]]:
    """Decode one 20D REL_EEF_ROT6D action row against an immutable 20D anchor."""
    act = np.asarray(action_row, dtype=np.float64)
    anc = np.asarray(anchor20, dtype=np.float64)
    dt = _validate_delta_t(delta_t)
    if act.shape != (20,) or not np.all(np.isfinite(act)):
        raise ValueError(f"action_row must be finite with shape (20,), got {act.shape}")
    if anc.shape != (20,) or not np.all(np.isfinite(anc)):
        raise ValueError(f"anchor20 must be finite with shape (20,), got {anc.shape}")

    goals: list[tuple[np.ndarray, np.ndarray, float]] = []
    for offset in (0, 10):
        p_yam_anchor = anc[offset : offset + 3]
        r_yam_anchor = rot6d_to_rotmat(anc[offset + 3 : offset + 9])
        d_p = act[offset : offset + 3]
        d_r = rot6d_to_rotmat(act[offset + 3 : offset + 9])
        a_grip = act[offset + 9]

        p_g1_goal = (p_yam_anchor + d_p) - dt
        r_yam_goal = d_r @ r_yam_anchor
        r_g1_goal = r_yam_goal @ R_G1_TCP_FROM_YAM_GRASP.T
        g_goal = float(np.clip(a_grip, 0.0, 1.0))
        goals.append((p_g1_goal, r_g1_goal, g_goal))
    return goals[0], goals[1]


def decode_action_chunk(
    actions: npt.ArrayLike,
    anchor20: npt.ArrayLike,
    delta_t: npt.ArrayLike = DELTA_T_DEFAULT,
) -> list[tuple[tuple[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray, float]]]:
    """Validate finite (H, 20) action chunk (H >= 1) and decode every row against anchor20."""
    chunk = np.asarray(actions, dtype=np.float64)
    if chunk.ndim != 2 or chunk.shape[0] < 1 or chunk.shape[1] != 20 or not np.all(np.isfinite(chunk)):
        raise ValueError(f"actions must be finite with shape (H, 20) and H >= 1, got {chunk.shape}")
    return [decode_action_row(row, anchor20, delta_t=delta_t) for row in chunk]


def stationary_arm_mask_variable(
    actions: npt.ArrayLike,
    *,
    position_threshold: float = 0.002,
    rotation_threshold: float = np.pi / 180.0,
) -> np.ndarray:
    """Generalization of stationary_arm_mask for arbitrary finite (H, 20) chunks."""
    chunk = np.asarray(actions, dtype=np.float64)
    if chunk.ndim != 2 or chunk.shape[0] < 1 or chunk.shape[1] != 20 or not np.all(np.isfinite(chunk)):
        raise ValueError(f"actions must be finite with shape (H, 20) and H >= 1, got {chunk.shape}")
    for name, threshold in (
        ("position_threshold", position_threshold),
        ("rotation_threshold", rotation_threshold),
    ):
        if np.ndim(threshold) != 0 or not np.isfinite(threshold) or threshold <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    h = chunk.shape[0]
    if h < 2:
        return np.zeros(2, dtype=np.bool_)

    pair_i, pair_j = np.triu_indices(h, k=1)
    stationary = np.zeros(2, dtype=np.bool_)
    for arm, offset in enumerate((0, 10)):
        positions = chunk[:, offset : offset + 3]
        position_spread = float(np.linalg.norm(positions[pair_i] - positions[pair_j], axis=-1).max())
        rotations = np.stack([rot6d_to_rotmat(row[offset + 3 : offset + 9]) for row in chunk])
        relative = rotations[pair_i] @ rotations[pair_j].transpose(0, 2, 1)
        skew = np.stack(
            (
                relative[:, 2, 1] - relative[:, 1, 2],
                relative[:, 0, 2] - relative[:, 2, 0],
                relative[:, 1, 0] - relative[:, 0, 1],
            ),
            axis=-1,
        )
        sin_angle = 0.5 * np.linalg.norm(skew, axis=-1)
        cos_angle = 0.5 * (np.trace(relative, axis1=1, axis2=2) - 1.0)
        rotation_spread = float(np.arctan2(sin_angle, cos_angle).max())
        stationary[arm] = position_spread <= position_threshold and rotation_spread <= rotation_threshold
    return stationary if np.count_nonzero(stationary) == 1 else np.zeros(2, dtype=np.bool_)


def stationary_arm_mask(
    actions: npt.ArrayLike,
    *,
    position_threshold: float = 0.002,
    rotation_threshold: float = np.pi / 180.0,
) -> np.ndarray:
    """Identify the sole stationary arm in a finite (5, 20) Rot6D chunk.

    Exact parity with ``Ora.ora.robot.controllers.EefPoseController.stationary_arm_mask``.
    """
    chunk = np.asarray(actions, dtype=np.float64)
    if chunk.shape != (5, 20) or not np.isfinite(chunk).all():
        raise ValueError(f"actions must be finite with shape (5, 20), got {chunk.shape}")
    return stationary_arm_mask_variable(
        chunk,
        position_threshold=position_threshold,
        rotation_threshold=rotation_threshold,
    )
