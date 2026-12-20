"""MuJoCo tabletop scene builder and state helpers for Galbot G1."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from g1_ora.kinematics.frame_align import (
    DELTA_T_DEFAULT,
    MJ_GRIP_CLOSED,
    MJ_GRIP_OPEN,
    ora_grip_to_mujoco,
)
from g1_ora.kinematics import ik_7dof as _ik
from g1_ora.kinematics.ik_7dof import (
    DEFAULT_HEAD_Q,
    DEFAULT_LEG_Q,
    G1_HOME_LOW_Q16,
    G1_HOME_Q16,
    GRIPPER_JOINTS,
    HEAD_JOINTS,
    LEFT_ARM_JOINTS,
    LEG_JOINTS,
    LOW_LEG_Q,
    RIGHT_ARM_JOINTS,
)

G1_BASE_XML = Path("/home/galbot/galbot_ws/src/galbot_one_golf_description/mjcf/galbot_one_golf_fixed_base.xml")

TABLE_POS = (0.62, 0.0, 0.70)
TABLE_HALF_SIZE = (0.34, 0.65, 0.02)
TABLE_RGBA = (0.90, 0.88, 0.84, 1.0)
Z_TABLE_G1 = 0.72

FLOOR_RGBA = (0.84, 0.84, 0.83, 1.0)
STUDIO_WALL_RGBA = (0.88, 0.88, 0.87, 1.0)
STUDIO_WALL_GROUP = 1

TRAY_POS = (0.60, -0.22, Z_TABLE_G1)
TRAY_HALF_INNER = 0.07
TRAY_WALL_THICK = 0.01
TRAY_WALL_HEIGHT = 0.022
TRAY_BASE_HALF_Z = 0.002

BLOCK_HALF_SIZE = 0.024
BLOCK_MASS = 0.08
BLOCK_FRICTION = (1.5, 0.01, 0.001)
OBJECT_SPECS: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("red_block", (0.86, 0.16, 0.16, 1.0)),
    ("blue_block", (0.18, 0.36, 0.86, 1.0)),
    ("green_block", (0.18, 0.72, 0.28, 1.0)),
)

_GRIPPER_FOLLOWER_COEFFS: tuple[tuple[str, float], ...] = (
    ("r_inner_knuckle_joint", -1.0),
    ("r_finger_joint", 1.0),
    ("l_knuckle_joint", 1.0),
    ("l_inner_knuckle_joint", 1.0),
    ("l_finger_joint", -1.0),
)


def _sample_object_poses(seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Deterministically sample non-overlapping block (pos, quat_wxyz) on the tabletop."""
    rng = np.random.default_rng(int(seed))
    x_lo, x_hi = 0.46, 0.66
    y_lo, y_hi = -0.18, 0.22
    z = Z_TABLE_G1 + BLOCK_HALF_SIZE

    placed_xy: list[tuple[float, float]] = []
    poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    tray_x, tray_y = TRAY_POS[0], TRAY_POS[1]
    tray_keepout = TRAY_HALF_INNER + TRAY_WALL_THICK + BLOCK_HALF_SIZE + 0.065
    min_block_sep = 0.085

    for name, _ in OBJECT_SPECS:
        chosen: tuple[float, float] | None = None
        for _ in range(256):
            x = float(rng.uniform(x_lo, x_hi))
            y = float(rng.uniform(y_lo, y_hi))
            if abs(x - tray_x) < tray_keepout and abs(y - tray_y) < tray_keepout:
                continue
            if any(math.hypot(x - px, y - py) < min_block_sep for px, py in placed_xy):
                continue
            chosen = (x, y)
            break
        if chosen is None:
            # Deterministic fallback grid clear of target_tray at (0.60, -0.22).
            idx = len(placed_xy)
            chosen = (0.50 + 0.07 * (idx % 2), 0.02 + 0.08 * idx)
        placed_xy.append(chosen)
        yaw = float(rng.uniform(-0.6, 0.6))
        pos = np.array([chosen[0], chosen[1], z], dtype=np.float64)
        quat = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)
        poses[name] = (pos, quat)
    return poses


def _add_camera_xyaxes(
    body: Any,
    name: str,
    pos: list[float],
    xyaxes: list[float],
    fovy: float,
) -> None:
    cam = body.add_camera(name=name, pos=pos, fovy=float(fovy))
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = list(xyaxes)


def _validate_vec(val: np.ndarray | None, default: np.ndarray, size: int, name: str) -> np.ndarray:
    arr = np.asarray(default if val is None else val, dtype=np.float64).reshape(-1)
    if arr.shape != (size,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite with length {size}, got shape {arr.shape}")
    return arr.copy()


def _is_finger_collision_geom(geom: Any) -> bool:
    parent = geom.parent
    pname = parent.name if parent is not None else ""
    return ("_gripper_" in pname and pname.endswith("_finger_link")) and (
        int(geom.contype) > 0 or int(geom.conaffinity) > 0
    )


def build_g1_tabletop_spec(
    seed: int = 0,
    *,
    leg_q: np.ndarray | None = None,
    head_q: np.ndarray | None = None,
    wrist_tilt_deg: float = 0.0,
) -> mujoco.MjSpec:
    """Build a MuJoCo MjSpec wrapping G1_BASE_XML with tabletop, studio walls, objects, and 3 cameras."""
    if not G1_BASE_XML.is_file():
        raise FileNotFoundError(f"G1 base MJCF not found: {G1_BASE_XML}")

    _validate_vec(leg_q, _ik.DEFAULT_LEG_Q, 5, "leg_q")
    _validate_vec(head_q, _ik.DEFAULT_HEAD_Q, 2, "head_q")
    tilt_deg = float(wrist_tilt_deg)
    if not math.isfinite(tilt_deg):
        raise ValueError(f"wrist_tilt_deg must be finite, got {wrist_tilt_deg}")

    spec = mujoco.MjSpec.from_file(str(G1_BASE_XML))
    spec.visual.global_.offwidth = 2560
    spec.visual.global_.offheight = 1600

    # Neutralize the base MJCF checkerboard floor plane into a light-grey matte floor.
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.material = ""
            g.rgba = list(FLOOR_RGBA)

    # Visual-only light-grey matte studio walls in group 1 (rendered by robot cameras, hidden in orbit views).
    # Soft emission keeps vertical walls light grey under the overhead downward-pointing base light.
    wall_mat = spec.add_material(name="studio_wall_mat")
    wall_mat.rgba = list(STUDIO_WALL_RGBA)
    wall_mat.emission = 0.55
    wall_mat.specular = 0.0
    wall_mat.shininess = 0.0
    for wall_name, wall_pos, wall_size in (
        ("studio_back_wall", [1.18, 0.0, 1.10], [0.01, 0.95, 1.20]),
        ("studio_left_wall", [0.55, 0.85, 1.10], [0.70, 0.01, 1.20]),
        ("studio_right_wall", [0.55, -0.85, 1.10], [0.70, 0.01, 1.20]),
    ):
        spec.worldbody.add_geom(
            name=wall_name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=wall_pos,
            size=wall_size,
            material="studio_wall_mat",
            rgba=list(STUDIO_WALL_RGBA),
            contype=0,
            conaffinity=0,
            group=STUDIO_WALL_GROUP,
        )

    # Boost gripper finger pad contact friction/stiffness and widen gripper actuator force limits.
    # priority=1 prevents averaging down with default block solref/solimp; impratio=10 and stiffer
    # gripper equality constraints prevent linkage mush and lateral slip under clamping load.
    spec.option.impratio = 10.0
    for g in spec.geoms:
        if _is_finger_collision_geom(g):
            g.priority = 1
            g.condim = 6
            g.friction = [3.0, 0.05, 0.005]
            g.solref = [0.004, 1.0]
            g.solimp = [0.99, 0.995, 0.001, float(g.solimp[3]), float(g.solimp[4])]

    for eq in spec.equalities:
        eq.solref = [0.002, 1.0]
        eq.solimp = [0.99, 0.995, 0.001, float(eq.solimp[3]), float(eq.solimp[4])]

    for act in spec.actuators:
        if act.name in ("left_gripper_joint", "right_gripper_joint") or act.target in (
            "left_gripper_joint",
            "right_gripper_joint",
        ):
            act.forcerange = [-12.0, 12.0]
            act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE

    # Rigid tabletop body whose top surface lies at Z_TABLE_G1 = 0.72 m.
    table_mat = spec.add_material(name="play_table_mat")
    table_mat.rgba = list(TABLE_RGBA)
    table_mat.specular = 0.0
    table_mat.shininess = 0.0
    table = spec.worldbody.add_body(name="play_table", pos=list(TABLE_POS))
    table.add_geom(
        name="play_table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(TABLE_HALF_SIZE),
        material="play_table_mat",
        rgba=list(TABLE_RGBA),
        friction=[1.0, 0.01, 0.001],
        contype=1,
        conaffinity=1,
        group=2,
    )
    # Visual-only support legs under the tabletop (no collision interference).
    leg_h = (TABLE_POS[2] - TABLE_HALF_SIZE[2]) * 0.5
    leg_z = -(TABLE_HALF_SIZE[2] + leg_h)
    for lx in (-TABLE_HALF_SIZE[0] + 0.04, TABLE_HALF_SIZE[0] - 0.04):
        for ly in (-TABLE_HALF_SIZE[1] + 0.05, TABLE_HALF_SIZE[1] - 0.05):
            table.add_geom(
                name=f"play_table_leg_{'p' if lx > 0 else 'n'}{'p' if ly > 0 else 'n'}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[lx, ly, leg_z],
                size=[0.02, leg_h, 0.0],
                rgba=[0.32, 0.34, 0.37, 1.0],
                contype=0,
                conaffinity=0,
                group=2,
            )

    # Target tray at [0.60, -0.22, 0.72] with 0.14 x 0.14 m interior and 0.022 m low rim walls.
    tray = spec.worldbody.add_body(name="target_tray", pos=list(TRAY_POS))
    tray_rgba = [0.88, 0.76, 0.45, 1.0]
    outer = TRAY_HALF_INNER + TRAY_WALL_THICK
    wall_c = TRAY_HALF_INNER + 0.5 * TRAY_WALL_THICK
    wall_hz = 0.5 * TRAY_WALL_HEIGHT
    tray.add_geom(
        name="target_tray_base",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, TRAY_BASE_HALF_Z],
        size=[outer, outer, TRAY_BASE_HALF_Z],
        rgba=tray_rgba,
        friction=[1.2, 0.01, 0.001],
        contype=1,
        conaffinity=1,
        group=2,
    )
    for wname, wpos, wsize in (
        ("target_tray_wall_px", [wall_c, 0.0, wall_hz], [0.5 * TRAY_WALL_THICK, outer, wall_hz]),
        ("target_tray_wall_nx", [-wall_c, 0.0, wall_hz], [0.5 * TRAY_WALL_THICK, outer, wall_hz]),
        ("target_tray_wall_py", [0.0, wall_c, wall_hz], [TRAY_HALF_INNER, 0.5 * TRAY_WALL_THICK, wall_hz]),
        ("target_tray_wall_ny", [0.0, -wall_c, wall_hz], [TRAY_HALF_INNER, 0.5 * TRAY_WALL_THICK, wall_hz]),
    ):
        tray.add_geom(
            name=wname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=wpos,
            size=wsize,
            rgba=tray_rgba,
            friction=[1.2, 0.01, 0.001],
            contype=1,
            conaffinity=1,
            group=2,
        )

    # Graspable freejoint blocks placed deterministically from seed.
    poses = _sample_object_poses(seed)
    for name, rgba in OBJECT_SPECS:
        pos, quat = poses[name]
        body = spec.worldbody.add_body(name=name, pos=pos.tolist(), quat=quat.tolist())
        body.add_freejoint(name=f"{name}_freejoint")
        body.add_geom(
            name=f"{name}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[BLOCK_HALF_SIZE, BLOCK_HALF_SIZE, BLOCK_HALF_SIZE],
            rgba=list(rgba),
            mass=BLOCK_MASS,
            friction=list(BLOCK_FRICTION),
            contype=1,
            conaffinity=1,
            group=2,
        )

    # Top camera pitched -60.0 deg at raised torso (leg_q=[0.65,1.60,0.95,0,0], head_q=[0,0.45]):
    # world look=[0.50, 0, -0.866], right=[0, -1, 0], up=[0.866, 0, 0.50], z≈1.4625 m (+0.7425 m above table).
    _add_camera_xyaxes(
        spec.body("head_link2"),
        name="top",
        pos=[0.105, -0.04, 0.0],
        xyaxes=[0.0, 0.0, -1.0, 0.562246, -0.826970, 0.0],
        fovy=45.15,
    )
    # Wrist cameras retain stock 5.2 deg mount when wrist_tilt_deg == 0.0; positive wrist_tilt_deg
    # pitches optical axis (-Z_cam) downward toward fingers around image +X axis.
    tilt_rad = math.radians(tilt_deg)
    wrist_xyaxes = [0.0, 1.0, 0.0, math.cos(tilt_rad), 0.0, math.sin(tilt_rad)]
    _add_camera_xyaxes(
        spec.body("left_wrist_camera_link"),
        name="left_wrist",
        pos=[0.0, 0.0, 0.020],
        xyaxes=wrist_xyaxes,
        fovy=58.0,
    )
    _add_camera_xyaxes(
        spec.body("right_wrist_camera_link"),
        name="right_wrist",
        pos=[0.0, 0.0, 0.020],
        xyaxes=wrist_xyaxes,
        fovy=58.0,
    )
    return spec


def _set_joint_qpos(model: mujoco.MjModel, data: mujoco.MjData, joint_name: str, value: float) -> None:
    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jnt_id < 0:
        raise KeyError(f"Joint {joint_name!r} not found in MuJoCo model")
    data.qpos[int(model.jnt_qposadr[jnt_id])] = float(value)


def set_pose_and_sync_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q16: np.ndarray,
    leg_q: np.ndarray | None = None,
    head_q: np.ndarray | None = None,
) -> None:
    """Set leg, head, arm, and equality-coupled gripper joints, zero qvel, sync ctrl, and mj_forward."""
    q16_arr = np.asarray(q16, dtype=np.float64).reshape(16)
    if not np.all(np.isfinite(q16_arr)):
        raise ValueError("Joint pose vectors must be finite")
    leg_arr = _validate_vec(leg_q, _ik.DEFAULT_LEG_Q, 5, "leg_q")
    head_arr = _validate_vec(head_q, _ik.DEFAULT_HEAD_Q, 2, "head_q")

    for name, val in zip(LEG_JOINTS, leg_arr):
        _set_joint_qpos(model, data, name, float(val))
    for name, val in zip(HEAD_JOINTS, head_arr):
        _set_joint_qpos(model, data, name, float(val))
    for name, val in zip(LEFT_ARM_JOINTS, q16_arr[0:7]):
        _set_joint_qpos(model, data, name, float(val))
    for name, val in zip(RIGHT_ARM_JOINTS, q16_arr[8:15]):
        _set_joint_qpos(model, data, name, float(val))

    for side, g_ora in (("left", float(q16_arr[7])), ("right", float(q16_arr[15]))):
        g_mj = ora_grip_to_mujoco(g_ora)
        _set_joint_qpos(model, data, f"{side}_gripper_joint", g_mj)
        for suffix, coeff in _GRIPPER_FOLLOWER_COEFFS:
            _set_joint_qpos(model, data, f"{side}_gripper_{suffix}", coeff * g_mj)

    data.qvel[:] = 0.0

    for act_id in range(model.nu):
        if model.actuator_trntype[act_id] == mujoco.mjtTrn.mjTRN_JOINT:
            jnt_id = int(model.actuator_trnid[act_id, 0])
            if jnt_id >= 0:
                data.ctrl[act_id] = data.qpos[int(model.jnt_qposadr[jnt_id])]

    mujoco.mj_forward(model, data)


def _collect_object_poses(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, dict[str, list[float]]]:
    out: dict[str, dict[str, list[float]]] = {}
    for name, _ in OBJECT_SPECS:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            out[name] = {
                "pos": data.xpos[bid].astype(float).tolist(),
                "quat": data.xquat[bid].astype(float).tolist(),
            }
    return out


def randomize_objects(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    seed: int,
    *,
    q16: np.ndarray | None = None,
    leg_q: np.ndarray | None = None,
    head_q: np.ndarray | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Deterministically reset freejoint tabletop object poses without recompiling MJCF."""
    q16_arr = _validate_vec(q16, _ik.G1_HOME_Q16, 16, "q16")
    leg_arr = _validate_vec(leg_q, _ik.DEFAULT_LEG_Q, 5, "leg_q")
    head_arr = _validate_vec(head_q, _ik.DEFAULT_HEAD_Q, 2, "head_q")
    poses = _sample_object_poses(seed)
    for name, (pos, quat) in poses.items():
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_freejoint")
        if jnt_id < 0:
            raise KeyError(f"Freejoint '{name}_freejoint' not found in MuJoCo model")
        qadr = int(model.jnt_qposadr[jnt_id])
        data.qpos[qadr : qadr + 3] = pos
        data.qpos[qadr + 3 : qadr + 7] = quat

    set_pose_and_sync_state(model, data, q16_arr, leg_q=leg_arr, head_q=head_arr)
    for _ in range(20):
        mujoco.mj_step(model, data)
    set_pose_and_sync_state(model, data, q16_arr, leg_q=leg_arr, head_q=head_arr)
    return _collect_object_poses(model, data)


def compile_g1_tabletop_model(
    seed: int = 0,
    *,
    leg_q: np.ndarray | None = None,
    head_q: np.ndarray | None = None,
    q16: np.ndarray | None = None,
    wrist_tilt_deg: float = 0.0,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, Any]]:
    """Compile the G1 tabletop MjSpec, initialize pose, settle objects, and return (model, data, meta)."""
    leg_arr = _validate_vec(leg_q, _ik.DEFAULT_LEG_Q, 5, "leg_q")
    head_arr = _validate_vec(head_q, _ik.DEFAULT_HEAD_Q, 2, "head_q")
    q16_arr = _validate_vec(q16, _ik.G1_HOME_Q16, 16, "q16")

    spec = build_g1_tabletop_spec(
        seed=seed,
        leg_q=leg_arr,
        head_q=head_arr,
        wrist_tilt_deg=wrist_tilt_deg,
    )
    model = spec.compile()
    data = mujoco.MjData(model)

    set_pose_and_sync_state(model, data, q16_arr, leg_q=leg_arr, head_q=head_arr)
    for _ in range(20):
        mujoco.mj_step(model, data)
    set_pose_and_sync_state(model, data, q16_arr, leg_q=leg_arr, head_q=head_arr)

    meta: dict[str, Any] = {
        "seed": int(seed),
        "z_table_g1": Z_TABLE_G1,
        "table_pos": TABLE_POS,
        "table_half_size": TABLE_HALF_SIZE,
        "tray_pos": TRAY_POS,
        "leg_q": leg_arr.tolist(),
        "head_q": head_arr.tolist(),
        "wrist_tilt_deg": float(wrist_tilt_deg),
        "objects": [name for name, _ in OBJECT_SPECS],
        "cameras": ("top", "left_wrist", "right_wrist"),
        "object_poses": _collect_object_poses(model, data),
    }
    return model, data, meta
