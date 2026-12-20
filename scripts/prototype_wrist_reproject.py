#!/usr/bin/env python3
"""Prototype & visual verification for G1 -> YAM D405 wrist RGB-D view reprojection.

Modes:
  1. Default (MuJoCo): renders the exact same tabletop + target objects from
     G1's wrist camera (RGB + metric depth), reprojects to YAM's wrist camera
     pose, and compares side-by-side against native MuJoCo YAM ``yam_box_visual.xml``.
  2. ``--from-npz <file.npz>``: runs the exact same reprojection on a saved RGB-D capture.
  3. ``--from-hpu <tcp://host:port>``: fetches a read-only ``capture_rgbd`` frame
     from an HPU bridge started with ``--enable-wrist-depth`` and reprojects it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import cv2
import mujoco
import numpy as np

from g1_ora.kinematics.frame_align import R_G1_TCP_FROM_YAM_GRASP, T_TCP_TO_GRASP_OFFSET
from g1_ora.kinematics.ik_7dof import DEFAULT_G1_XML, DEFAULT_HEAD_Q, DEFAULT_LEG_Q, G1_HOME_Q16
from g1_ora.vision.wrist_reproject import (
    DEFAULT_WRIST_FOVY_DEG,
    DEFAULT_WRIST_HEIGHT,
    DEFAULT_WRIST_WIDTH,
    DEFAULT_YAM_XML,
    R_G1_LINK_TO_OPTICAL,
    R_MJ_CAM_TO_OPTICAL,
    CameraIntrinsics,
    WristReprojector,
    benchmark_reprojector,
    derive_g1_to_yam_transform,
    derive_transform_from_hpu_extrinsic,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "recordings" / "wrist_reproject_preview.png"


def _mat_to_mj_quat(rot: np.ndarray) -> list[float]:
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(rot, dtype=np.float64).reshape(9))
    return quat.tolist()


def _colorize_depth(depth_m: np.ndarray, vmin: float = 0.08, vmax: float = 0.60) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m > 0.01)
    norm = np.clip((depth_m - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    u8 = np.rint(norm * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb[~valid] = (24, 24, 28)
    return rgb


def _draw_crosshair(img: np.ndarray, uv: tuple[float, float], color: tuple[int, int, int], label: str = "") -> np.ndarray:
    out = img.copy()
    u, v = int(round(uv[0])), int(round(uv[1]))
    h, w = out.shape[:2]
    if 0 <= u < w and 0 <= v < h:
        cv2.drawMarker(out, (u, v), (0, 0, 0), cv2.MARKER_CROSS, 20, 3, cv2.LINE_AA)
        cv2.drawMarker(out, (u, v), color, cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)
        if label:
            cv2.putText(
                out,
                label,
                (min(max(u + 10, 6), w - 180), min(max(v - 8, 18), h - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    return out


def _add_panel_banner(img: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    h, w = img.shape[:2]
    bar_h = 46
    canvas = np.full((h + bar_h, w, 3), (26, 28, 34), dtype=np.uint8)
    canvas[bar_h:, :, :] = img
    cv2.putText(canvas, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 244, 248), 1, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 195, 220), 1, cv2.LINE_AA)
    return canvas


def _add_tabletop_and_objects(
    spec: mujoco.MjSpec,
    T_world_from_grasp: np.ndarray,
    *,
    prefix: str = "proto_",
) -> None:
    """Attach identical textured tabletop + colored target objects relative to the grasp frame."""
    # Place tabletop directly below the grasp point along world-ish grasp +Y? No:
    # We compute objects in the canonical GRASP frame so BOTH G1 and YAM see the EXACT
    # same 3D scene relative to their grasp point regardless of arm world pose!
    # In grasp frame (OpenCV-ish): +X right, +Y down (toward table), +Z forward (away from wrist).
    # Place a tilted-horizontal tabletop plane at y = +0.06 m (6 cm below grasp point).
    # Objects sit directly on top of the tabletop plane (y = +0.06 - height/2).
    R_wg = T_world_from_grasp[:3, :3]
    p_wg = T_world_from_grasp[:3, 3]

    scene_body = spec.worldbody.add_body(
        name=f"{prefix}scene",
        pos=p_wg.tolist(),
        quat=_mat_to_mj_quat(R_wg),
    )

    # Checkerboard tabletop slab at y_g = +0.06 m (top surface at y_g = +0.055 m).
    table_top_y = 0.055
    tile_n = 7
    tile_sz = 0.045
    for ix in range(-tile_n // 2, tile_n // 2 + 1):
        for iz in range(-1, 6):
            cx = ix * tile_sz
            cz = iz * tile_sz
            is_dark = (ix + iz) % 2 == 0
            rgba = [0.76, 0.72, 0.66, 1.0] if is_dark else [0.90, 0.87, 0.81, 1.0]
            scene_body.add_geom(
                name=f"{prefix}tile_{ix}_{iz}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[tile_sz * 0.495, 0.005, tile_sz * 0.495],
                pos=[cx, table_top_y + 0.005, cz],
                rgba=rgba,
                contype=0,
                conaffinity=0,
            )

    # Distinct colored target objects anchored in grasp frame:
    # 1. Red cube RIGHT AT grasp point (x=0, z=0.015) — tests exact scale & alignment!
    red_h = 0.040
    scene_body.add_geom(
        name=f"{prefix}red_cube",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, red_h / 2.0, 0.020],
        pos=[0.000, table_top_y - red_h / 2.0, 0.005],
        rgba=[0.88, 0.20, 0.20, 1.0],
        contype=0,
        conaffinity=0,
    )
    # White dot on top of red cube
    scene_body.add_geom(
        name=f"{prefix}red_marker",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.006, 0.001, 0.006],
        pos=[0.000, table_top_y - red_h - 0.001, 0.005],
        rgba=[0.96, 0.96, 0.96, 1.0],
        contype=0,
        conaffinity=0,
    )

    # 2. Blue cylinder to the right & slightly closer (tests parallax & occlusion)
    blue_h = 0.052
    scene_body.add_geom(
        name=f"{prefix}blue_cyl",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.016, blue_h / 2.0, 0.0],
        pos=[0.058, table_top_y - blue_h / 2.0, -0.015],
        quat=_mat_to_mj_quat(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)),
        rgba=[0.18, 0.42, 0.88, 1.0],
        contype=0,
        conaffinity=0,
    )

    # 3. Green tall block to the left & slightly further
    green_h = 0.060
    scene_body.add_geom(
        name=f"{prefix}green_box",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.018, green_h / 2.0, 0.018],
        pos=[-0.062, table_top_y - green_h / 2.0, 0.032],
        rgba=[0.18, 0.72, 0.34, 1.0],
        contype=0,
        conaffinity=0,
    )

    # 4. Yellow flat tray further forward
    scene_body.add_geom(
        name=f"{prefix}yellow_tray",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.055, 0.006, 0.038],
        pos=[0.010, table_top_y - 0.006, 0.115],
        rgba=[0.92, 0.76, 0.18, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Overhead light relative to scene so both models get matching illumination
    scene_body.add_light(
        pos=[0.0, -0.5, -0.15],
        dir=[0.0, 1.0, 0.25],
        diffuse=[0.75, 0.75, 0.75],
        specular=[0.20, 0.20, 0.20],
        castshadow=False,
    )


def _render_mujoco_rgbd(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int = DEFAULT_WRIST_WIDTH,
    height: int = DEFAULT_WRIST_HEIGHT,
) -> tuple[np.ndarray, np.ndarray]:
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=cam_name)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=cam_name)
        depth_m = renderer.render().astype(np.float32)
    return rgb, depth_m


def _set_g1_pose(model: mujoco.MjModel, data: mujoco.MjData, q16: np.ndarray = G1_HOME_Q16) -> None:
    for i, val in enumerate(DEFAULT_LEG_Q, 1):
        data.qpos[int(model.jnt_qposadr[model.joint(f"leg_joint{i}").id])] = float(val)
    for i, val in enumerate(DEFAULT_HEAD_Q, 1):
        data.qpos[int(model.jnt_qposadr[model.joint(f"head_joint{i}").id])] = float(val)
    for i in range(7):
        data.qpos[int(model.jnt_qposadr[model.joint(f"left_arm_joint{i+1}").id])] = float(q16[i])
        data.qpos[int(model.jnt_qposadr[model.joint(f"right_arm_joint{i+1}").id])] = float(q16[8 + i])
    # Open grippers nicely (0.85 rad)
    for side in ("left", "right"):
        q_grip = 0.85
        data.qpos[int(model.jnt_qposadr[model.joint(f"{side}_gripper_joint").id])] = q_grip
        for sfx, ratio in (
            ("r_inner_knuckle_joint", -1.0),
            ("r_finger_joint", 1.0),
            ("l_knuckle_joint", 1.0),
            ("l_inner_knuckle_joint", 1.0),
            ("l_finger_joint", -1.0),
        ):
            data.qpos[int(model.jnt_qposadr[model.joint(f"{side}_gripper_{sfx}").id])] = ratio * q_grip
    mujoco.mj_forward(model, data)


def _render_mujoco_comparison(side: str, output_path: Path, artifact_copy: Path | None) -> dict[str, object]:
    reproj, tf = WristReprojector.from_mujoco(side=side, splat_size=2, hole_fill_radius=3)

    # --- G1 render with optical camera attached rigidly to {side}_wrist_camera_link ---
    g1_spec = mujoco.MjSpec.from_file(str(DEFAULT_G1_XML))
    g1_spec.visual.global_.offwidth = max(int(g1_spec.visual.global_.offwidth), DEFAULT_WRIST_WIDTH)
    g1_spec.visual.global_.offheight = max(int(g1_spec.visual.global_.offheight), DEFAULT_WRIST_HEIGHT)
    # R_link_from_mj_cam = R_link_from_optical @ R_optical_from_mj_cam
    R_link_from_mj_cam = R_G1_LINK_TO_OPTICAL @ R_MJ_CAM_TO_OPTICAL.T
    g1_spec.body(f"{side}_wrist_camera_link").add_camera(
        name=f"proto_{side}_g1_cam",
        pos=[0.0, 0.0, 0.0],
        quat=_mat_to_mj_quat(R_link_from_mj_cam),
        fovy=DEFAULT_WRIST_FOVY_DEG,
    )
    # Compute G1 grasp pose first on base model so we can attach the shared tabletop scene
    m_g1_tmp = g1_spec.compile()
    d_g1_tmp = mujoco.MjData(m_g1_tmp)
    _set_g1_pose(m_g1_tmp, d_g1_tmp)
    tcp_bid = int(m_g1_tmp.body(f"{side}_gripper_tcp_link").id)
    p_tcp = d_g1_tmp.xpos[tcp_bid]
    R_tcp = d_g1_tmp.xmat[tcp_bid].reshape(3, 3)
    T_w_g1_grasp = np.eye(4, dtype=np.float64)
    T_w_g1_grasp[:3, :3] = R_tcp @ R_G1_TCP_FROM_YAM_GRASP
    T_w_g1_grasp[:3, 3] = p_tcp + R_tcp @ T_TCP_TO_GRASP_OFFSET

    _add_tabletop_and_objects(g1_spec, T_w_g1_grasp, prefix="g1_")
    m_g1 = g1_spec.compile()
    d_g1 = mujoco.MjData(m_g1)
    _set_g1_pose(m_g1, d_g1)
    g1_rgb, g1_depth = _render_mujoco_rgbd(m_g1, d_g1, f"proto_{side}_g1_cam")

    # --- YAM native render with exact same objects attached relative to {side}_grasp_site ---
    yam_path = REPO_ROOT / DEFAULT_YAM_XML
    y_spec = mujoco.MjSpec.from_file(str(yam_path))
    # Hide original YAM walls/table so the shared grasp-frame tabletop isn't occluded
    for geom in list(y_spec.geoms):
        if geom.name in ("floor", "back_wall", "left_wall", "right_wall"):
            y_spec.delete(geom)
    for body in list(y_spec.bodies):
        if body.name == "play_table":
            y_spec.delete(body)
    m_y_tmp = y_spec.compile()
    d_y_tmp = mujoco.MjData(m_y_tmp)
    mujoco.mj_resetDataKeyframe(m_y_tmp, d_y_tmp, 0)
    # Open YAM gripper fully (0.0475 m)
    d_y_tmp.qpos[int(m_y_tmp.jnt_qposadr[m_y_tmp.joint(f"{side}_left_finger").id])] = 0.0475
    d_y_tmp.qpos[int(m_y_tmp.jnt_qposadr[m_y_tmp.joint(f"{side}_right_finger").id])] = -0.0475
    mujoco.mj_forward(m_y_tmp, d_y_tmp)
    sid = int(m_y_tmp.site(f"{side}_grasp_site").id)
    T_w_y_grasp = np.eye(4, dtype=np.float64)
    T_w_y_grasp[:3, :3] = d_y_tmp.site_xmat[sid].reshape(3, 3)
    T_w_y_grasp[:3, 3] = d_y_tmp.site_xpos[sid]

    _add_tabletop_and_objects(y_spec, T_w_y_grasp, prefix="yam_")
    m_y = y_spec.compile()
    d_y = mujoco.MjData(m_y)
    mujoco.mj_resetDataKeyframe(m_y, d_y, 0)
    d_y.qpos[int(m_y.jnt_qposadr[m_y.joint(f"{side}_left_finger").id])] = 0.0475
    d_y.qpos[int(m_y.jnt_qposadr[m_y.joint(f"{side}_right_finger").id])] = -0.0475
    mujoco.mj_forward(m_y, d_y)
    yam_rgb, _yam_depth = _render_mujoco_rgbd(m_y, d_y, side)

    # --- Reproject + Benchmark ---
    res = reproj.reproject(g1_rgb, g1_depth)
    bench = benchmark_reprojector(reproj, g1_rgb, g1_depth, iters=40, warmup=10)

    # --- Build crisp 4-panel (2x2) comparison PNG ---
    p1 = _add_panel_banner(
        _draw_crosshair(g1_rgb, tf.grasp_uv_g1, (0, 255, 120), "G1 grasp"),
        f"1. G1 {side.upper()} D405 Raw (640x360, fovy=58)",
        f"dist={tf.g1_cam_to_grasp_m*100:.2f} cm | pitch=5.16 deg | grasp uv=({tf.grasp_uv_g1[0]:.1f},{tf.grasp_uv_g1[1]:.1f})",
    )
    p2 = _add_panel_banner(
        _colorize_depth(g1_depth, vmin=0.08, vmax=0.55),
        "2. G1 Wrist Depth (meters, TURBO 0.08-0.55m)",
        f"valid={float((g1_depth > 0.03).mean())*100:.1f}% | range=[{float(g1_depth.min()):.2f}, {float(g1_depth.max()):.2f}] m",
    )
    p3 = _add_panel_banner(
        _draw_crosshair(res.rgb, tf.grasp_uv_yam, (0, 255, 255), "YAM grasp"),
        "3. Reprojected G1 -> YAM Pose (Z-buf 2x2 + 3x3 fill)",
        f"{bench['mean_ms']:.2f} ms (p95={bench['p95_ms']:.2f}) | total_hole={res.hole_ratio*100:.1f}% | in_frustum_hole={res.in_frustum_hole_ratio*100:.2f}%",
    )
    p4 = _add_panel_banner(
        _draw_crosshair(yam_rgb, tf.grasp_uv_yam, (0, 255, 255), "YAM grasp"),
        f"4. Native MuJoCo YAM {side.upper()} View (yam_box_visual.xml)",
        f"dist={tf.yam_cam_to_grasp_m*100:.2f} cm | pitch=50.05 deg | grasp uv=({tf.grasp_uv_yam[0]:.1f},{tf.grasp_uv_yam[1]:.1f})",
    )

    top_row = np.hstack([p1, p2])
    bot_row = np.hstack([p3, p4])
    grid = np.vstack([top_row, bot_row])

    # Footer bar with exact transform summary
    footer_h = 34
    footer = np.full((footer_h, grid.shape[1], 3), (18, 20, 26), dtype=np.uint8)
    t_vec = tf.T_yam_cam_from_g1_cam[:3, 3]
    footer_text = (
        f"T_yam_cam_from_g1_cam ({side}): baseline={tf.baseline_m*100:.2f} cm  "
        f"t=[{t_vec[0]:+.4f}, {t_vec[1]:+.4f}, {t_vec[2]:+.4f}] m  "
        f"tilt_diff={tf.optical_axis_tilt_diff_deg:.2f} deg  "
        f"frustum_cov={res.frustum_coverage*100:.1f}%  "
        f"bench={bench['mean_ms']:.2f} ms/frame"
    )
    cv2.putText(footer, footer_text, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 232, 245), 1, cv2.LINE_AA)
    final_rgb = np.vstack([grid, footer])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))
    if artifact_copy is not None and artifact_copy.resolve() != output_path.resolve():
        artifact_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_path, artifact_copy)

    return {"transform": tf.summary(), "benchmark": bench, "output": str(output_path)}


def _render_real_comparison(
    rgb: np.ndarray,
    depth_m: np.ndarray,
    reproj: WristReprojector,
    tf_label: str,
    grasp_uv_g1: tuple[float, float],
    grasp_uv_yam: tuple[float, float],
    output_path: Path,
    artifact_copy: Path | None,
) -> dict[str, object]:
    res = reproj.reproject(rgb, depth_m)
    bench = benchmark_reprojector(reproj, rgb, depth_m, iters=30, warmup=5)
    p1 = _add_panel_banner(
        _draw_crosshair(rgb, grasp_uv_g1, (0, 255, 120), "G1 grasp"),
        "1. G1 Real Wrist RGB",
        tf_label,
    )
    p2 = _add_panel_banner(
        _colorize_depth(depth_m, vmin=0.05, vmax=0.70),
        "2. G1 Real Wrist Depth (meters)",
        f"valid={float(((depth_m > 0.03) & np.isfinite(depth_m)).mean())*100:.1f}%",
    )
    p3 = _add_panel_banner(
        _draw_crosshair(res.rgb, grasp_uv_yam, (0, 255, 255), "YAM grasp"),
        "3. Reprojected G1 -> YAM View",
        f"{bench['mean_ms']:.2f} ms | hole={res.hole_ratio*100:.1f}% | in_frustum={res.in_frustum_hole_ratio*100:.2f}%",
    )
    grid = np.hstack([p1, p2, p3])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    if artifact_copy is not None and artifact_copy.resolve() != output_path.resolve():
        artifact_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_path, artifact_copy)
    return {"benchmark": bench, "output": str(output_path)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prototype G1->YAM wrist RGB-D reprojection.")
    parser.add_argument("--side", choices=("left", "right"), default="left")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--artifact-copy", type=Path, default=None)
    parser.add_argument("--from-npz", type=Path, default=None, help="Run on saved .npz (rgb, depth, [depth_scale, K])")
    parser.add_argument("--from-hpu", type=str, default=None, help="Fetch read-only capture_rgbd from HPU bridge URL")
    parser.add_argument("--save-npz", type=Path, default=None, help="Optional path to save fetched HPU RGB-D .npz")
    parser.add_argument("--use-hpu-calib", action="store_true", help="Use real calibrated HPU K & extrinsic_base_link")
    args = parser.parse_args(argv)

    if args.from_npz is not None:
        data = np.load(str(args.from_npz), allow_pickle=False)
        rgb = data["rgb"]
        depth = data["depth"].astype(np.float32)
        depth_scale = float(data["depth_scale"]) if "depth_scale" in data else 1.0
        depth_m = depth * depth_scale
        dst_k = CameraIntrinsics.from_fovy(DEFAULT_WRIST_WIDTH, DEFAULT_WRIST_HEIGHT, DEFAULT_WRIST_FOVY_DEG)
        src_k = CameraIntrinsics.from_matrix(data["K"], rgb.shape[1], rgb.shape[0]) if "K" in data else dst_k
        tf = derive_g1_to_yam_transform(args.side, intrinsics=dst_k)
        reproj = WristReprojector(tf.T_yam_cam_from_g1_cam, src_intrinsics=src_k, dst_intrinsics=dst_k)
        report = _render_real_comparison(
            rgb, depth_m, reproj, f"npz={args.from_npz.name}", tf.grasp_uv_g1, tf.grasp_uv_yam, args.output, args.artifact_copy
        )
        print(report)
        return 0

    if args.from_hpu is not None:
        import base64
        import zlib
        from g1_ora.hpu_bridge import HpuBridgeClient
        from g1_ora.kinematics.ik_7dof import G1ArmIK7DoF

        with HpuBridgeClient(args.from_hpu, timeout_s=5.0) as client:
            resp = client.request("capture_rgbd", side=args.side)
            if not resp.get("ok"):
                print(f"capture_rgbd failed: {resp.get('error')}", file=sys.stderr)
                return 1
            rgb_bytes = base64.b64decode(resp["rgb_jpeg_b64"])
            depth_raw = base64.b64decode(resp["depth_b64"])
            if resp.get("depth_encoding") == "zlib+base64":
                depth_raw = zlib.decompress(depth_raw)
            rgb_bgr = cv2.imdecode(np.frombuffer(rgb_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if rgb_bgr is None:
                print("Failed to decode RGB JPEG from capture_rgbd", file=sys.stderr)
                return 1
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            h, w = int(resp["height"]), int(resp["width"])
            depth_scale_inv = float(resp.get("depth_scale", 1000.0))
            depth_u16 = np.frombuffer(depth_raw, dtype="<u2").reshape(h, w)
            depth_m = depth_u16.astype(np.float32) / max(depth_scale_inv, 1e-6)
            if args.save_npz is not None:
                args.save_npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    str(args.save_npz),
                    rgb=rgb,
                    depth=depth_u16,
                    depth_scale=np.float32(1.0 / max(depth_scale_inv, 1e-6)),
                    side=args.side,
                )
            dst_k = CameraIntrinsics.from_fovy(DEFAULT_WRIST_WIDTH, DEFAULT_WRIST_HEIGHT, DEFAULT_WRIST_FOVY_DEG)
            intr = resp.get("intrinsic")
            src_k = CameraIntrinsics.from_matrix(intr["K"], w, h) if isinstance(intr, dict) and "K" in intr else dst_k
            ext = resp.get("extrinsic_base_link")
            if args.use_hpu_calib and ext is not None:
                st = client.request("get_state")
                q16 = np.array(st["left_arm"] + [0.0] + st["right_arm"] + [0.0], dtype=np.float64)
                ik = G1ArmIK7DoF(leg_q=st["leg_q"], head_q=st["head_q"])
                (p_l, r_l), (p_r, r_r) = ik.tcp_poses(q16)
                p_tcp, r_tcp = (p_l, r_l) if args.side == "left" else (p_r, r_r)
                # Shift grasp back to tcp because tcp_poses returns grasp pose
                p_tcp = p_tcp - r_tcp @ T_TCP_TO_GRASP_OFFSET
                ext_pose = ext[0] if isinstance(ext, (list, tuple)) and len(ext) == 2 and isinstance(ext[0], (list, tuple)) else ext
                tf = derive_transform_from_hpu_extrinsic(args.side, ext_pose, p_tcp, r_tcp, intrinsics=dst_k)
                label = f"HPU calibrated {args.side} (baseline={tf.baseline_m*100:.2f}cm)"
            else:
                tf = derive_g1_to_yam_transform(args.side, intrinsics=dst_k)
                label = f"HPU nominal {args.side} (baseline={tf.baseline_m*100:.2f}cm)"
            reproj = WristReprojector(tf.T_yam_cam_from_g1_cam, src_intrinsics=src_k, dst_intrinsics=dst_k)
            report = _render_real_comparison(
                rgb, depth_m, reproj, label, tf.grasp_uv_g1, tf.grasp_uv_yam, args.output, args.artifact_copy
            )
            print(report)
            return 0

    report = _render_mujoco_comparison(args.side, args.output, args.artifact_copy)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
