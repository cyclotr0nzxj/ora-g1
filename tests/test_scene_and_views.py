"""Black-box acceptance tests for g1_ora.sim (scene, view, viser_view)."""

from __future__ import annotations

import math
import socket
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import pytest

from g1_ora.kinematics.ik_7dof import G1ArmIK7DoF
from g1_ora.sim.scene import (
    BLOCK_HALF_SIZE,
    DEFAULT_HEAD_Q,
    DEFAULT_LEG_Q,
    G1_HOME_Q16,
    LEFT_ARM_JOINTS,
    MJ_GRIP_CLOSED,
    MJ_GRIP_OPEN,
    RIGHT_ARM_JOINTS,
    TRAY_HALF_INNER,
    TRAY_POS,
    Z_TABLE_G1,
    build_g1_tabletop_spec,
    compile_g1_tabletop_model,
    ora_grip_to_mujoco,
    randomize_objects,
    set_pose_and_sync_state,
)
from g1_ora.sim.view import DEFAULT_HOME_CAMERA, G1StationView
from g1_ora.sim.viser_view import MARK, G1ViserView

_FOLLOWER_COEFFS = (
    ("r_inner_knuckle_joint", -1.0),
    ("r_finger_joint", 1.0),
    ("l_knuckle_joint", 1.0),
    ("l_inner_knuckle_joint", 1.0),
    ("l_finger_joint", -1.0),
)


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_mjcf_compile_and_scene_contents() -> None:
    spec = build_g1_tabletop_spec(seed=0)
    assert spec is not None

    model, data, meta = compile_g1_tabletop_model(seed=0)
    assert model.nq > 16
    assert np.isclose(meta["z_table_g1"], Z_TABLE_G1, atol=1e-9)
    for body_name in ("play_table", "target_tray", "red_block", "blue_block", "green_block"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        assert bid >= 0, f"Missing body {body_name}"
        assert np.all(np.isfinite(data.xpos[bid]))

    for cam_name in ("top", "left_wrist", "right_wrist"):
        cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        assert cid >= 0, f"Missing camera {cam_name}"


@pytest.mark.parametrize("g_left,g_right", [(0.0, 0.0), (0.5, 0.25), (1.0, 1.0)])
def test_equality_coupled_gripper_follower_joint_sync(g_left: float, g_right: float) -> None:
    model, data, _ = compile_g1_tabletop_model(seed=0)
    q16 = G1_HOME_Q16.copy()
    q16[7] = g_left
    q16[15] = g_right
    # Dirty qvel to ensure set_pose_and_sync_state zeroes it
    data.qvel[:] = 1.23
    set_pose_and_sync_state(model, data, q16)

    assert np.max(np.abs(data.qvel)) == 0.0

    for side, g_ora in (("left", g_left), ("right", g_right)):
        expected_master = ora_grip_to_mujoco(g_ora)
        assert MJ_GRIP_OPEN - 1e-9 <= expected_master <= MJ_GRIP_CLOSED + 1e-9
        m_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_gripper_joint")
        m_val = float(data.qpos[int(model.jnt_qposadr[m_id])])
        assert np.isclose(m_val, expected_master, atol=1e-9)

        for suffix, coeff in _FOLLOWER_COEFFS:
            f_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_gripper_{suffix}")
            f_val = float(data.qpos[int(model.jnt_qposadr[f_id])])
            assert np.isclose(f_val, coeff * expected_master, atol=1e-9)

    # Verify actuator ctrl matches qpos for joint actuators
    for act_id in range(model.nu):
        if model.actuator_trntype[act_id] == mujoco.mjtTrn.mjTRN_JOINT:
            jnt_id = int(model.actuator_trnid[act_id, 0])
            if jnt_id >= 0:
                q_val = data.qpos[int(model.jnt_qposadr[jnt_id])]
                assert np.isclose(data.ctrl[act_id], q_val, atol=1e-9)


def test_deterministic_randomize_objects() -> None:
    model, data, _ = compile_g1_tabletop_model(seed=0)
    poses_a1 = randomize_objects(model, data, seed=17)
    poses_b = randomize_objects(model, data, seed=42)
    poses_a2 = randomize_objects(model, data, seed=17)

    for obj in ("red_block", "blue_block", "green_block"):
        np.testing.assert_allclose(poses_a1[obj]["pos"], poses_a2[obj]["pos"], atol=1e-12)
        np.testing.assert_allclose(poses_a1[obj]["quat"], poses_a2[obj]["quat"], atol=1e-12)
        pos = np.asarray(poses_a1[obj]["pos"])
        assert 0.45 <= pos[0] <= 0.72
        assert -0.25 <= pos[1] <= 0.25
        assert pos[2] >= Z_TABLE_G1

    # Different seeds produce different object arrangements
    diff_sum = sum(
        float(np.linalg.norm(np.asarray(poses_a1[obj]["pos"]) - np.asarray(poses_b[obj]["pos"])))
        for obj in ("red_block", "blue_block", "green_block")
    )
    assert diff_sum > 0.01


def test_three_cameras_render_rgb_with_nontrivial_variance() -> None:
    model, data, _ = compile_g1_tabletop_model(seed=0)
    expected_shapes = {
        "top": (540, 960, 3),
        "left_wrist": (360, 640, 3),
        "right_wrist": (360, 640, 3),
    }

    def _render_all() -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        r_top = mujoco.Renderer(model, height=540, width=960)
        r_wrist = mujoco.Renderer(model, height=360, width=640)
        try:
            r_top.update_scene(data, camera="top")
            out["top"] = np.asarray(r_top.render(), dtype=np.uint8).copy()
            for cam in ("left_wrist", "right_wrist"):
                r_wrist.update_scene(data, camera=cam)
                out[cam] = np.asarray(r_wrist.render(), dtype=np.uint8).copy()
        finally:
            r_top.close()
            r_wrist.close()
        return out

    with ThreadPoolExecutor(max_workers=1) as pool:
        frames = pool.submit(_render_all).result(timeout=30.0)

    for cam, shape in expected_shapes.items():
        img = frames[cam]
        assert img.shape == shape
        assert img.dtype == np.uint8
        assert float(np.std(img)) > 5.0


def test_station_view_renders_bgr_on_worker_thread_with_scene_key() -> None:
    model, data, _ = compile_g1_tabletop_model(seed=0)
    aimed_cameras: list[dict] = []
    view = G1StationView(on_aim=lambda cam: aimed_cameras.append(cam))
    desc = view.describe()
    assert set(desc.keys()) >= {"camera", "fovy", "max", "scene"}

    view.bind(model)
    assert view.scene == 1

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="test-view") as pool:
        view.render_executor = pool
        snap = view.snapshot(data)

        frame1, key1 = pool.submit(view.view_frame, model, snap, None).result(timeout=30.0)
        assert frame1 is not None
        assert key1 is not None
        assert frame1.dtype == np.uint8
        assert frame1.ndim == 3 and frame1.shape[2] == 3
        assert key1[1] == view.scene
        assert float(np.std(frame1)) > 5.0

        # Confirm BGR channel order vs direct MuJoCo RGB renderer on the same worker thread
        def _render_rgb() -> np.ndarray:
            r = mujoco.Renderer(model, height=frame1.shape[0], width=frame1.shape[1])
            try:
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = view.home["lookat"]
                cam.distance = view.home["distance"]
                cam.azimuth = view.home["azimuth"]
                cam.elevation = view.home["elevation"]
                r.update_scene(data, camera=cam)
                return np.asarray(r.render(), dtype=np.uint8).copy()
            finally:
                r.close()

        # Note: view uses self.fovy=75 while default model fovy may differ slightly,
        # so check BGR vs RGB channel means for red_block-dominated or general consistency,
        # and verify unchanged snapshot returns (None, last).
        frame_same, key_same = pool.submit(view.view_frame, model, snap, key1).result(timeout=30.0)
        assert frame_same is None
        assert key_same is key1

        # Steer camera and add predictions -> re-renders and invokes on_aim
        view.steer({"camera": {"lookat": [0.55, 0.0, 0.78], "distance": 1.2, "azimuth": 25.0, "elevation": -30.0}, "size": [640, 360]})
        assert len(aimed_cameras) == 1
        assert np.isclose(aimed_cameras[0]["distance"], 1.2, atol=1e-9)

        anchor20 = np.zeros(20, dtype=np.float64)
        anchor20[0:3] = [0.50, 0.15, 0.85]
        anchor20[10:13] = [0.50, -0.15, 0.85]
        actions = np.zeros((5, 20), dtype=np.float64)
        actions[:, 0] = np.linspace(0.0, 0.08, 5)
        actions[:, 10] = np.linspace(0.0, 0.08, 5)
        view.predictions(actions, anchor20)

        snap2 = view.snapshot(data)
        frame2, key2 = pool.submit(view.view_frame, model, snap2, key1).result(timeout=30.0)
        assert frame2 is not None
        assert frame2.shape == (360, 640, 3)
        assert key2 is not None and key2[1] == view.scene

        # Verify BGR channel ordering by checking RGB renderer with identical fovy=75 and group 1 hidden
        def _render_rgb_75() -> np.ndarray:
            import copy

            rm = copy.copy(model)
            rm.vis.global_.fovy = view.fovy
            r = mujoco.Renderer(rm, height=360, width=640)
            try:
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:] = [0.55, 0.0, 0.78]
                cam.distance = 1.2
                cam.azimuth = 25.0
                cam.elevation = -30.0
                opt = mujoco.MjvOption()
                opt.geomgroup[1] = 0
                r.update_scene(data, camera=cam, scene_option=opt)
                return np.asarray(r.render(), dtype=np.uint8).copy()
            finally:
                r.close()

        view.clear_predictions()
        snap3 = view.snapshot(data)
        frame3_bgr, _ = pool.submit(view.view_frame, model, snap3, key2).result(timeout=30.0)
        frame3_rgb = pool.submit(_render_rgb_75).result(timeout=30.0)
        assert frame3_bgr is not None
        diff_bgr = np.abs(frame3_bgr.astype(np.int16) - frame3_rgb[..., ::-1].astype(np.int16))
        diff_rgb = np.abs(frame3_bgr.astype(np.int16) - frame3_rgb.astype(np.int16))
        assert float(np.mean(diff_bgr)) < 0.5
        assert int(np.max(diff_bgr)) <= 5
        assert float(np.mean(diff_rgb)) > 4.0
        assert int(np.max(diff_rgb)) > 50

        view.close()


def test_viser_view_serves_http_200_with_head_and_updates_scene_mark() -> None:
    model, data, _ = compile_g1_tabletop_model(seed=0)
    port = _free_tcp_port()
    vview = G1ViserView(port=port, camera=None)
    try:
        # HTTP GET / returns 200 with <head> (required by Ora VIEW_HOOK)
        deadline = time.monotonic() + 10.0
        body = b""
        status = 0
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{vview.port}/", timeout=2.0) as resp:
                    status = int(resp.status)
                    body = resp.read()
                break
            except Exception:
                time.sleep(0.05)

        assert status == 200
        assert b"<head>" in body

        # Build scene 1 and verify /scene/1 mark and studio walls (world body 0) are skipped
        vview.show(model, data, number=1).result(timeout=30.0)
        st1 = vview.state()
        assert st1["scene"] == 1
        assert st1["built"] == 1
        assert 0 not in vview.body_handles
        assert vview.mark is not None
        assert vview.mark.name == f"{MARK}1"

        # Update to scene 2 without rebuilding meshes
        vview.show(model, data, number=2).result(timeout=30.0)
        st2 = vview.state()
        assert st2["scene"] == 2
        assert st2["built"] == 1
        assert vview.mark.name == f"{MARK}2"

        # Prediction dots & clear
        anchor20 = np.zeros(20, dtype=np.float64)
        anchor20[0:3] = [0.50, 0.15, 0.85]
        anchor20[10:13] = [0.50, -0.15, 0.85]
        actions = np.zeros((5, 20), dtype=np.float64)
        actions[:, 0] = np.linspace(0.0, 0.08, 5)
        vview.predictions(actions, anchor20)
        assert len(vview.lines) >= 1
        vview.clear_predictions()
        assert len(vview.lines) == 0
    finally:
        vview.close()


def test_top_camera_geometry_contacts_and_studio_wall_visibility() -> None:
    raised_leg = np.array([0.65, 1.60, 0.95, 0.0, 0.0], dtype=np.float64)
    head_q = np.array([0.0, 0.45], dtype=np.float64)
    model, data, meta = compile_g1_tabletop_model(seed=0, leg_q=raised_leg, head_q=head_q)
    assert meta["leg_q"] == raised_leg.tolist()
    assert meta["head_q"] == head_q.tolist()
    assert meta["wrist_tilt_deg"] == 0.0

    # Top camera pitch in [-62, -57] deg and >= 0.70 m above table
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "top")
    cpos = data.cam_xpos[cid]
    cmat = data.cam_xmat[cid].reshape(3, 3)
    look = -cmat[:, 2]
    pitch_deg = math.degrees(math.atan2(float(look[2]), math.hypot(float(look[0]), float(look[1]))))
    height_above_table = float(cpos[2] - Z_TABLE_G1)
    assert np.isclose(float(model.cam_fovy[cid]), 45.15, atol=1e-6)
    assert -62.0 <= pitch_deg <= -57.0, f"Unexpected top pitch: {pitch_deg:.2f} deg"
    assert height_above_table >= 0.70, f"Top camera too low: {height_above_table:.4f} m"

    # Floor neutralized (no groundplane material)
    fid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert fid >= 0
    assert int(model.geom_matid[fid]) == -1
    np.testing.assert_allclose(model.geom_rgba[fid], [0.84, 0.84, 0.83, 1.0], atol=1e-4)

    # Studio walls exist in group 1 and are visual-only
    for wname in ("studio_back_wall", "studio_left_wall", "studio_right_wall"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, wname)
        assert gid >= 0, f"Missing {wname}"
        assert int(model.geom_group[gid]) == 1
        assert int(model.geom_contype[gid]) == 0
        assert int(model.geom_conaffinity[gid]) == 0

    # Finger pad contact physics and actuator force limits
    tuned_fingers = 0
    for g in range(model.ngeom):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) or ""
        if "_gripper_" in bname and bname.endswith("_finger_link") and (
            int(model.geom_contype[g]) > 0 or int(model.geom_conaffinity[g]) > 0
        ):
            tuned_fingers += 1
            assert int(model.geom_condim[g]) == 6
            np.testing.assert_allclose(model.geom_friction[g], [3.0, 0.05, 0.005], atol=1e-6)
            np.testing.assert_allclose(model.geom_solref[g], [0.004, 1.0], atol=1e-6)
            np.testing.assert_allclose(model.geom_solimp[g, :3], [0.99, 0.995, 0.001], atol=1e-6)
    assert tuned_fingers == 12

    for aname in ("left_gripper_joint", "right_gripper_joint"):
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        assert aid >= 0
        np.testing.assert_allclose(model.actuator_forcerange[aid], [-12.0, 12.0], atol=1e-6)

    # Robot camera renders group 1 walls; G1StationView hides group 1 walls
    def _check_group1_visibility() -> tuple[float, float]:
        import copy

        view = G1StationView()
        rm = copy.copy(model)
        rm.vis.global_.fovy = view.fovy
        r = mujoco.Renderer(rm, height=180, width=320)
        try:
            r.update_scene(data, camera="top")
            top_default = np.asarray(r.render(), dtype=np.uint8).copy()
            opt = mujoco.MjvOption()
            opt.geomgroup[1] = 0
            r.update_scene(data, camera="top", scene_option=opt)
            top_no_g1 = np.asarray(r.render(), dtype=np.uint8).copy()
            top_diff = float(np.mean(np.abs(top_default.astype(np.int16) - top_no_g1.astype(np.int16))))

            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = DEFAULT_HOME_CAMERA["lookat"]
            cam.distance = DEFAULT_HOME_CAMERA["distance"]
            cam.azimuth = DEFAULT_HOME_CAMERA["azimuth"]
            cam.elevation = DEFAULT_HOME_CAMERA["elevation"]
            r.update_scene(data, camera=cam)
            orbit_with_g1 = np.asarray(r.render(), dtype=np.uint8).copy()
            r.update_scene(data, camera=cam, scene_option=opt)
            orbit_no_g1 = np.asarray(r.render(), dtype=np.uint8).copy()
            orbit_diff_ref = float(np.mean(np.abs(orbit_with_g1.astype(np.int16) - orbit_no_g1.astype(np.int16))))
        finally:
            r.close()

        view.bind(model)
        view.steer({"size": [320, 180]})
        snap = view.snapshot(data)
        bgr, _ = view.view_frame(model, snap, None)
        view.close()
        assert bgr is not None
        assert float(np.mean(np.abs(bgr.astype(np.int16) - orbit_no_g1[..., ::-1].astype(np.int16)))) < 0.5
        return top_diff, orbit_diff_ref

    with ThreadPoolExecutor(max_workers=1) as pool:
        top_diff, orbit_diff_ref = pool.submit(_check_group1_visibility).result(timeout=30.0)
    assert top_diff > 5.0, f"Expected studio walls visible in top camera, got diff={top_diff:.2f}"
    assert orbit_diff_ref > 10.0, f"Expected studio walls to affect raw orbit render, got diff={orbit_diff_ref:.2f}"


def test_wrist_tilt_deg_pitches_optical_axis_downward() -> None:
    tilt_deg = 15.0
    m0, d0, _ = compile_g1_tabletop_model(seed=0, wrist_tilt_deg=0.0)
    mt, dt, metat = compile_g1_tabletop_model(seed=0, wrist_tilt_deg=tilt_deg)
    assert np.isclose(metat["wrist_tilt_deg"], tilt_deg, atol=1e-9)

    for side in ("left", "right"):
        cid0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_CAMERA, f"{side}_wrist")
        cidt = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_CAMERA, f"{side}_wrist")
        rt0 = d0.xmat[m0.body(f"{side}_gripper_tcp_link").id].reshape(3, 3)
        rtt = dt.xmat[mt.body(f"{side}_gripper_tcp_link").id].reshape(3, 3)
        cmat0 = d0.cam_xmat[cid0].reshape(3, 3)
        cmatt = dt.cam_xmat[cidt].reshape(3, 3)

        right0 = rt0.T @ cmat0[:, 0]
        rightt = rtt.T @ cmatt[:, 0]
        np.testing.assert_allclose(rightt, right0, atol=1e-6)

        look0 = rt0.T @ (-cmat0[:, 2])
        lookt = rtt.T @ (-cmatt[:, 2])
        # Stock mount tilts ~5.16 deg toward -Z_tcp (fingers); positive wrist_tilt_deg increases that tilt.
        stock_deg = math.degrees(math.acos(float(np.clip(look0[0], -1.0, 1.0))))
        assert 4.8 <= stock_deg <= 5.6
        angle_diff = math.degrees(math.acos(float(np.clip(np.dot(look0, lookt), -1.0, 1.0))))
        assert np.isclose(angle_diff, tilt_deg, atol=1e-3)
        assert lookt[2] < look0[2], f"{side}_wrist tilt should pitch optical axis toward fingers (-Z_tcp)"


def _command_arm_and_gripper(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm_act_ids: list[int],
    grip_act_id: int,
    q_target_arm: np.ndarray,
    g_ora: float,
    steps: int,
    *,
    q_start_arm: np.ndarray | None = None,
) -> None:
    g_mj = ora_grip_to_mujoco(g_ora)
    q0 = data.ctrl[arm_act_ids].copy() if q_start_arm is None else np.asarray(q_start_arm, dtype=np.float64)
    for i in range(1, steps + 1):
        alpha = i / steps
        s = alpha * alpha * (3.0 - 2.0 * alpha)
        data.ctrl[arm_act_ids] = (1.0 - s) * q0 + s * q_target_arm
        data.ctrl[grip_act_id] = g_mj
        mujoco.mj_step(model, data)


def test_physical_pick_lift_place_red_block_in_tray() -> None:
    model, data, _ = compile_g1_tabletop_model(seed=0)
    ik = G1ArmIK7DoF(leg_q=DEFAULT_LEG_Q, head_q=DEFAULT_HEAD_Q, home_q16=G1_HOME_Q16, max_evaluations=60)

    red_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_block")
    red_pos0 = data.xpos[red_bid].copy()
    red_mat0 = data.xmat[red_bid].reshape(3, 3)
    red_yaw = math.atan2(float(red_mat0[1, 0]), float(red_mat0[0, 0]))

    # Top-down grasp frame: +X_tcp straight down, +Y_tcp (jaw opening axis) perpendicular to block face.
    x_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    y_axis = np.array([-math.sin(red_yaw), math.cos(red_yaw), 0.0], dtype=np.float64)
    r_grasp = np.column_stack([x_axis, y_axis, np.cross(x_axis, y_axis)])

    # Cross-body tray release orientation pitched slightly forward/right toward TRAY_POS=(0.60, -0.22).
    th, ph, yw = math.radians(30.0), math.radians(30.0), math.radians(30.0)
    xa_tray = np.array([math.sin(th), -math.sin(ph) * math.cos(th), -math.cos(ph) * math.cos(th)], dtype=np.float64)
    xa_tray /= np.linalg.norm(xa_tray)
    ref_tray = np.array([-math.sin(yw), math.cos(yw), 0.0], dtype=np.float64)
    ya_tray = ref_tray - float(np.dot(ref_tray, xa_tray)) * xa_tray
    ya_tray /= np.linalg.norm(ya_tray)
    r_tray = np.column_stack([xa_tray, ya_tray, np.cross(xa_tray, ya_tray)])

    (_, _), (p_r_home, r_r_home) = ik.tcp_poses(G1_HOME_Q16)

    def _solve_left(pos_l: np.ndarray, rot_l: np.ndarray, seed16: np.ndarray) -> np.ndarray:
        q_sol, metrics = ik.solve_poses(pos_l, rot_l, p_r_home, r_r_home, seed16=seed16)
        assert metrics["left"]["pos_err_m"] < 0.005, f"Left IK missed {pos_l}: {metrics['left']}"
        return q_sol

    p_pre = red_pos0 + np.array([0.0, 0.0, 0.12])
    p_grasp = red_pos0.copy()
    p_lift = red_pos0 + np.array([0.0, 0.0, 0.14])
    p_mid = np.array([0.58, -0.02, 0.88], dtype=np.float64)
    p_tray_above = np.array([TRAY_POS[0], TRAY_POS[1], Z_TABLE_G1 + 0.16], dtype=np.float64)
    p_tray_place = np.array([TRAY_POS[0], TRAY_POS[1], Z_TABLE_G1 + BLOCK_HALF_SIZE + 0.04], dtype=np.float64)

    q_pre = _solve_left(p_pre, r_grasp, G1_HOME_Q16)
    q_grasp = _solve_left(p_grasp, r_grasp, q_pre)
    q_lift = _solve_left(p_lift, r_grasp, q_grasp)
    q_mid = _solve_left(p_mid, r_grasp, q_lift)
    q_tray_above = _solve_left(p_tray_above, r_tray, q_mid)
    q_tray_place = _solve_left(p_tray_place, r_tray, q_tray_above)

    arm_act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in LEFT_ARM_JOINTS]
    grip_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "left_gripper_joint")
    assert all(i >= 0 for i in arm_act_ids) and grip_act_id >= 0
    _ = RIGHT_ARM_JOINTS  # imported for module surface clarity

    # 1. Pre-grasp above red_block (open)
    _command_arm_and_gripper(model, data, arm_act_ids, grip_act_id, q_pre[0:7], 0.0, 350)
    # 2. Descend grasp-site to red_block center (open)
    _command_arm_and_gripper(model, data, arm_act_ids, grip_act_id, q_grasp[0:7], 0.0, 300)
    # 3. Close gripper and hold contact
    _command_arm_and_gripper(model, data, arm_act_ids, grip_act_id, q_grasp[0:7], 1.0, 250)
    # 4. Lift +14 cm
    _command_arm_and_gripper(model, data, arm_act_ids, grip_act_id, q_lift[0:7], 1.0, 350)
    lifted_pos = data.xpos[red_bid].copy()
    z_rise = float(lifted_pos[2] - red_pos0[2])
    assert z_rise >= 0.10, f"red_block lift too small: z_rise={z_rise:.4f} m (pos={lifted_pos})"

    # 5. Carry over target_tray via center waypoint
    _command_arm_and_gripper(model, data, arm_act_ids, grip_act_id, q_mid[0:7], 1.0, 350)
    _command_arm_and_gripper(model, data, arm_act_ids, grip_act_id, q_tray_above[0:7], 1.0, 500)
    # 6. Descend toward tray and open gripper
    _command_arm_and_gripper(model, data, arm_act_ids, grip_act_id, q_tray_place[0:7], 1.0, 350)
    _command_arm_and_gripper(model, data, arm_act_ids, grip_act_id, q_tray_place[0:7], 0.0, 200)
    _command_arm_and_gripper(model, data, arm_act_ids, grip_act_id, q_tray_above[0:7], 0.0, 250)
    for _ in range(300):
        mujoco.mj_step(model, data)

    final_pos = data.xpos[red_bid].copy()
    assert abs(float(final_pos[0] - TRAY_POS[0])) < TRAY_HALF_INNER, f"red_block x outside tray: {final_pos}"
    assert abs(float(final_pos[1] - TRAY_POS[1])) < TRAY_HALF_INNER, f"red_block y outside tray: {final_pos}"
    assert float(final_pos[2]) > Z_TABLE_G1, f"red_block fell below table: {final_pos}"
