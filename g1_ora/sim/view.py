"""MuJoCo EGL station 3D view compatible with Ora StationServer."""

from __future__ import annotations

import copy
import math
import threading
import time
from typing import Any, Callable

import mujoco
import numpy as np

from g1_ora.sim.scene import DELTA_T_DEFAULT

VIEW_FOVY = 75.0
VIEW_MAX = (1600, 2560)  # (height, width)
VIEW_EPS = 2e-4
CHUNK_GAP = 0.012
CHUNK_RGBA = np.array([0.827, 0.490, 0.545, 0.95], dtype=np.float32)

DEFAULT_HOME_CAMERA: dict[str, Any] = {
    "lookat": [0.50, 0.0, 0.92],
    "distance": 1.75,
    "azimuth": 0.0,
    "elevation": -22.0,
}


def chunk_dots(points: np.ndarray, gap: float = CHUNK_GAP) -> np.ndarray:
    """Downsample 3D trajectory points to spaced dots at least ``gap`` meters apart."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) <= 1:
        return pts
    keep = [0]
    for i in range(1, len(pts)):
        if float(np.linalg.norm(pts[i] - pts[keep[-1]])) >= gap:
            keep.append(i)
    return pts[keep]


def _validate_camera(cam: dict[str, Any]) -> dict[str, Any]:
    lookat = [float(x) for x in cam["lookat"]]
    dist = float(cam["distance"])
    az = float(cam["azimuth"])
    el = float(cam["elevation"])
    vals = lookat + [dist, az, el]
    if len(vals) != 6 or not all(math.isfinite(x) for x in vals):
        raise ValueError(f"Invalid view camera: {cam!r}"[:200])
    return {
        "lookat": lookat,
        "distance": min(max(dist, 0.05), 50.0),
        "azimuth": az % 360.0,
        "elevation": min(max(el, -89.0), 89.0),
    }


def _extract_pose(pose_or_data: Any) -> np.ndarray:
    if hasattr(pose_or_data, "qpos"):
        return np.concatenate(
            (
                np.asarray(pose_or_data.qpos, dtype=np.float64).ravel(),
                np.asarray(pose_or_data.mocap_pos, dtype=np.float64).ravel(),
                np.asarray(pose_or_data.mocap_quat, dtype=np.float64).ravel(),
            )
        )
    return np.asarray(pose_or_data, dtype=np.float64).ravel()


class G1StationView:
    """Thread-safe 3D orbit view rendered via mujoco.Renderer (EGL) on the view thread."""

    def __init__(self, on_aim: Callable[[dict[str, Any]], None] | None = None):
        self.on_aim = on_aim
        self.home: dict[str, Any] = {
            "lookat": list(DEFAULT_HOME_CAMERA["lookat"]),
            "distance": float(DEFAULT_HOME_CAMERA["distance"]),
            "azimuth": float(DEFAULT_HOME_CAMERA["azimuth"]),
            "elevation": float(DEFAULT_HOME_CAMERA["elevation"]),
        }
        self.camera: dict[str, Any] | None = None
        self.fovy: float = VIEW_FOVY
        self.followed: bool = False
        self.scene: int = 0
        self.version: int = 0
        self.size: tuple[int, int] = (720, 1280)
        self.reversed: bool = True
        self.render_executor = None

        self.model: mujoco.MjModel | None = None
        self.lines: list[np.ndarray] = []
        self.steered: float = 0.0

        self._lock = threading.Lock()
        self._data_model: mujoco.MjModel | None = None
        self._data: mujoco.MjData | None = None
        self._renderer: mujoco.Renderer | None = None
        self._render_model_src: mujoco.MjModel | None = None
        self._render_model: mujoco.MjModel | None = None
        self._render_size: tuple[int, int] | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "camera": {
                "lookat": list(self.home["lookat"]),
                "distance": float(self.home["distance"]),
                "azimuth": float(self.home["azimuth"]),
                "elevation": float(self.home["elevation"]),
            },
            "fovy": float(self.fovy),
            "max": [VIEW_MAX[1], VIEW_MAX[0]],
            "scene": int(self.scene),
        }

    def bind(self, model: mujoco.MjModel) -> None:
        with self._lock:
            self.model = model
            self.lines = []
            self.scene += 1
            self.version += 1

    def touch(self) -> None:
        with self._lock:
            self.version += 1

    def steer(self, m: dict[str, Any]) -> None:
        aim_target: dict[str, Any] | None = None
        with self._lock:
            if "reversed" in m:
                self.reversed = bool(m["reversed"])
            if "camera" in m:
                self.steered = time.monotonic()
                cam = m["camera"]
                if cam is None:
                    self.camera = None
                else:
                    self.camera = _validate_camera(cam)
                self.followed = False
                aim_target = self.camera or self.home
            if "size" in m:
                w, h = (int(x) for x in m["size"])
                s = min(1.0, VIEW_MAX[1] / max(w, 1), VIEW_MAX[0] / max(h, 1))
                self.size = (max(64, int(h * s)), max(64, int(w * s)))
            self.version += 1
        if aim_target is not None and self.on_aim is not None:
            self.on_aim(dict(aim_target))

    def follow(self, cam: dict[str, Any]) -> None:
        validated = _validate_camera(cam)
        with self._lock:
            if time.monotonic() - self.steered > 1.0:
                self.camera = validated
                self.followed = True
                self.version += 1

    def predictions(
        self,
        actions: np.ndarray | None,
        anchor20: np.ndarray | None,
        delta_t: np.ndarray | None = DELTA_T_DEFAULT,
    ) -> None:
        lines: list[np.ndarray] = []
        if anchor20 is not None and actions is not None:
            act = np.asarray(actions, dtype=np.float64)
            if act.size > 0:
                act = act.reshape(-1, 20)
                anc = np.asarray(anchor20, dtype=np.float64).reshape(20)
                dt = DELTA_T_DEFAULT if delta_t is None else np.asarray(delta_t, dtype=np.float64).reshape(3)
                for c in (0, 10):
                    pts = anc[c : c + 3] + act[:, c : c + 3] - dt
                    lines.append(chunk_dots(pts))
        with self._lock:
            self.lines = lines
            self.version += 1

    def clear_predictions(self) -> None:
        with self._lock:
            self.lines = []
            self.version += 1

    def snapshot(self, data: mujoco.MjData) -> tuple[int, int, np.ndarray]:
        pose = np.concatenate(
            (
                np.asarray(data.qpos, dtype=np.float64).ravel(),
                np.asarray(data.mocap_pos, dtype=np.float64).ravel(),
                np.asarray(data.mocap_quat, dtype=np.float64).ravel(),
            )
        )
        with self._lock:
            return (self.version, self.scene, pose)

    def changed(self, last: tuple | None, model: mujoco.MjModel, snap: tuple) -> bool:
        if last is None:
            return True
        if last[0] != snap[0] or last[1] != snap[1] or last[3] is not model:
            return True
        if len(last[2]) != len(snap[2]):
            return True
        return float(np.max(np.abs(snap[2] - last[2]), initial=0.0)) >= VIEW_EPS

    def _ensure_data(self, model: mujoco.MjModel) -> mujoco.MjData:
        if self._data is None or self._data_model is not model:
            self._data_model = model
            self._data = mujoco.MjData(model)
        return self._data

    def _ensure_renderer(self, model: mujoco.MjModel, size: tuple[int, int]) -> mujoco.Renderer:
        if self._render_model_src is not model or self._render_model is None:
            rm = copy.copy(model)
            rm.vis.global_.fovy = float(self.fovy)
            self._render_model_src = model
            self._render_model = rm
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None

        rm = self._render_model
        h = min(int(size[0]), int(rm.vis.global_.offheight))
        w = min(int(size[1]), int(rm.vis.global_.offwidth))
        target_size = (max(64, h), max(64, w))
        if self._renderer is None or self._render_size != target_size:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(rm, height=target_size[0], width=target_size[1])
            self._render_size = target_size
        return self._renderer

    def view_frame(
        self,
        model: mujoco.MjModel | None,
        pose_snapshot: tuple | np.ndarray | mujoco.MjData,
        last: tuple | None,
    ) -> tuple[np.ndarray | None, tuple | None]:
        """Render a BGR frame onto the calling thread's EGL context if state/camera changed."""
        if model is None:
            return None, last

        with self._lock:
            cur_ver = self.version
            cur_scene = self.scene
            cur_cam = dict(self.camera or self.home)
            cur_size = self.size
            cur_lines = [pts.copy() for pts in self.lines]

        if isinstance(pose_snapshot, tuple) and len(pose_snapshot) >= 3:
            snap = (int(pose_snapshot[0]), int(pose_snapshot[1]), np.asarray(pose_snapshot[2], dtype=np.float64).ravel())
        else:
            snap = (cur_ver, cur_scene, _extract_pose(pose_snapshot))

        if not self.changed(last, model, snap):
            return None, last

        pose = snap[2]
        d = self._ensure_data(model)
        nq = int(model.nq)
        nm = int(model.nmocap)
        d.qpos[:] = pose[:nq]
        if nm > 0:
            d.mocap_pos[:] = pose[nq : nq + 3 * nm].reshape(nm, 3)
            d.mocap_quat[:] = pose[nq + 3 * nm : nq + 7 * nm].reshape(nm, 4)
        mujoco.mj_forward(model, d)

        renderer = self._ensure_renderer(model, cur_size)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = cur_cam["lookat"]
        cam.distance = float(cur_cam["distance"])
        cam.azimuth = float(cur_cam["azimuth"])
        cam.elevation = float(cur_cam["elevation"])

        opt = mujoco.MjvOption()
        opt.geomgroup[1] = 0
        renderer.update_scene(d, camera=cam, scene_option=opt)

        if cur_lines:
            ident = np.eye(3, dtype=np.float64).ravel()
            dot_size = np.array([0.0055, 0.0, 0.0], dtype=np.float64)
            scene = renderer.scene
            for pts in cur_lines:
                for pt in pts:
                    if scene.ngeom >= scene.maxgeom:
                        break
                    mujoco.mjv_initGeom(
                        scene.geoms[scene.ngeom],
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        dot_size,
                        np.asarray(pt, dtype=np.float64),
                        ident,
                        CHUNK_RGBA,
                    )
                    scene.ngeom += 1

        rgb = np.asarray(renderer.render(), dtype=np.uint8)
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        return bgr, (snap[0], snap[1], snap[2].copy(), model)

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            finally:
                self._renderer = None
                self._render_model = None
                self._render_model_src = None
                self._render_size = None

    def close(self) -> None:
        if self.render_executor is not None:
            self.render_executor.submit(self._close_renderer).result()
        else:
            self._close_renderer()
