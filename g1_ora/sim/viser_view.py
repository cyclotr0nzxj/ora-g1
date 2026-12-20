"""Viser 3D web viewer for Galbot G1 MuJoCo scene using viser + trimesh (no mjviser)."""

from __future__ import annotations

import hashlib
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

import mujoco
import numpy as np
import trimesh
from PIL import Image

from g1_ora.sim.scene import DELTA_T_DEFAULT
from g1_ora.sim.view import DEFAULT_HOME_CAMERA, chunk_dots

GROUND_RGB = (242, 235, 213)
FLOOR_RGB = (226, 214, 180)
CHUNK_RGB = (211, 125, 139)
SHADOW_FLOOR = 0.18
TEXTURE_SIDE = 1024
MARK = "/scene/"


def camera_basis(cam: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert {lookat, distance, azimuth, elevation} (deg) -> (position, forward, up)."""
    az = np.radians(float(cam["azimuth"]))
    el = np.radians(float(cam["elevation"]))
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float64)
    pos = np.asarray(cam["lookat"], dtype=np.float64) - float(cam["distance"]) * fwd
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    rn = float(np.linalg.norm(right))
    if rn < 1e-8:
        right = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        right /= rn
    return pos, fwd, np.cross(right, fwd)


def camera_from_pose(position: np.ndarray, look_at: np.ndarray) -> dict[str, Any]:
    """Convert (position, look_at) -> {lookat, distance, azimuth, elevation} (deg)."""
    pos = np.asarray(position, dtype=np.float64).reshape(3)
    at = np.asarray(look_at, dtype=np.float64).reshape(3)
    v = at - pos
    d = max(float(np.linalg.norm(v)), 1e-6)
    return {
        "lookat": [float(x) for x in at],
        "distance": d,
        "azimuth": float(np.degrees(np.arctan2(v[1], v[0]))),
        "elevation": float(np.degrees(np.arcsin(np.clip(v[2] / d, -1.0, 1.0)))),
    }


def _resolve_rgba(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    rgba = np.asarray(model.geom_rgba[geom_id], dtype=np.float64)
    mat_id = int(model.geom_matid[geom_id])
    if mat_id >= 0 and np.allclose(rgba, [0.5, 0.5, 0.5, 1.0]):
        rgba = np.asarray(model.mat_rgba[mat_id], dtype=np.float64)
    return np.clip(rgba, 0.0, 1.0)


def _extract_texture_image(model: mujoco.MjModel, tex_id: int) -> Image.Image:
    adr = int(model.tex_adr[tex_id])
    h = int(model.tex_height[tex_id])
    w = int(model.tex_width[tex_id])
    c = int(model.tex_nchannel[tex_id])
    arr = np.asarray(model.tex_data[adr : adr + h * w * c], dtype=np.uint8)
    if c == 1:
        img = Image.fromarray(arr.reshape(h, w), mode="L")
    elif c == 3:
        img = Image.fromarray(arr.reshape(h, w, 3), mode="RGB")
    elif c == 4:
        img = Image.fromarray(arr.reshape(h, w, 4), mode="RGBA")
    else:
        img = Image.fromarray(arr.reshape(h, w, c)[:, :, :3], mode="RGB")
    if max(h, w) > TEXTURE_SIDE:
        img = img.copy()
        img.thumbnail((TEXTURE_SIDE, TEXTURE_SIDE), Image.Resampling.BILINEAR)
    if img.mode in ("RGB", "L"):
        img.format = "JPEG"
    return img


def _geom_transform(model: mujoco.MjModel, geom_id: int) -> np.ndarray:
    mat9 = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat9, model.geom_quat[geom_id])
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = mat9.reshape(3, 3)
    tf[:3, 3] = model.geom_pos[geom_id]
    return tf


def _geom_to_trimesh(
    model: mujoco.MjModel,
    geom_id: int,
    tex_cache: dict[int, Image.Image],
) -> tuple[trimesh.Trimesh | None, bool]:
    """Convert a MuJoCo geom into a local-frame trimesh.Trimesh and return (mesh, is_textured)."""
    gtype = int(model.geom_type[geom_id])
    rgba = _resolve_rgba(model, geom_id)
    if rgba[3] <= 0.0:
        return None, False
    rgba_u8 = np.rint(rgba * 255.0).astype(np.uint8)

    if gtype == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = int(model.geom_dataid[geom_id])
        if mesh_id < 0:
            return None, False
        v0 = int(model.mesh_vertadr[mesh_id])
        nv = int(model.mesh_vertnum[mesh_id])
        f0 = int(model.mesh_faceadr[mesh_id])
        nf = int(model.mesh_facenum[mesh_id])
        if nv == 0 or nf == 0:
            return None, False
        verts = np.asarray(model.mesh_vert[v0 : v0 + nv], dtype=np.float64)
        faces = np.asarray(model.mesh_face[f0 : f0 + nf], dtype=np.int64)

        mat_id = int(model.geom_matid[geom_id])
        tex_id = int(model.mat_texid[mat_id, mujoco.mjtTextureRole.mjTEXROLE_RGB]) if mat_id >= 0 else -1
        nt = int(model.mesh_texcoordnum[mesh_id])
        if tex_id >= 0 and nt > 0:
            t0 = int(model.mesh_texcoordadr[mesh_id])
            ft = np.asarray(model.mesh_facetexcoord[f0 : f0 + nf], dtype=np.int64)
            if np.all(ft >= 0):
                texcoords = np.asarray(model.mesh_texcoord[t0 : t0 + nt], dtype=np.float64)
                pairs = faces.ravel() * nt + ft.ravel()
                uniq_pairs, inv = np.unique(pairs, return_inverse=True)
                uv_verts = verts[uniq_pairs // nt]
                uv_raw = texcoords[uniq_pairs % nt]
                # MuJoCo flips V (1 - v_obj) relative to OBJ; trimesh flips V back on GLB export.
                uv = np.column_stack([uv_raw[:, 0], 1.0 - uv_raw[:, 1]]).astype(np.float32)
                uv_faces = inv.reshape(-1, 3)

                if tex_id not in tex_cache:
                    tex_cache[tex_id] = _extract_texture_image(model, tex_id)
                img = tex_cache[tex_id]
                mat = trimesh.visual.material.PBRMaterial(
                    baseColorTexture=img,
                    baseColorFactor=rgba_u8,
                    metallicFactor=0.0,
                    roughnessFactor=1.0,
                )
                mesh = trimesh.Trimesh(
                    vertices=uv_verts,
                    faces=uv_faces,
                    visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
                    process=False,
                )
                mesh.apply_transform(_geom_transform(model, geom_id))
                return mesh, True

        vcolors = np.tile(rgba_u8, (len(verts), 1))
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=vcolors, process=False)
        mesh.apply_transform(_geom_transform(model, geom_id))
        return mesh, False

    size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2.0 * size[:3])
    elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=float(size[0]))
    elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=float(size[0]), height=2.0 * float(size[1]), sections=24)
    elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(height=2.0 * float(size[1]), radius=float(size[0]), count=[16, 16])
    elif gtype == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        mesh.apply_scale(size[:3])
    else:
        return None, False

    mesh.visual.vertex_colors = np.tile(rgba_u8, (len(mesh.vertices), 1))
    mesh.apply_transform(_geom_transform(model, geom_id))
    return mesh, False


def _extract_pose_array(data_or_pose: Any) -> np.ndarray:
    if hasattr(data_or_pose, "qpos"):
        return np.concatenate(
            (
                np.asarray(data_or_pose.qpos, dtype=np.float64).ravel(),
                np.asarray(data_or_pose.mocap_pos, dtype=np.float64).ravel(),
                np.asarray(data_or_pose.mocap_quat, dtype=np.float64).ravel(),
            )
        )
    return np.asarray(data_or_pose, dtype=np.float64).ravel()


def _mesh_content_key(mesh: trimesh.Trimesh) -> str:
    h = hashlib.blake2b(digest_size=12)
    h.update(np.ascontiguousarray(mesh.vertices, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(mesh.faces, dtype=np.int32).tobytes())
    return h.hexdigest()


class G1ViserView:
    """Interactive 3D Viser web view synchronized with the Galbot G1 MuJoCo simulation."""

    def __init__(
        self,
        port: int,
        camera: dict[str, Any] | None = None,
        on_camera: Callable[[dict[str, Any]], None] | None = None,
        pose: Callable[[], tuple[mujoco.MjModel | None, Any]] | None = None,
    ):
        import viser

        self.camera: dict[str, Any] = dict(camera) if camera is not None else {
            "lookat": list(DEFAULT_HOME_CAMERA["lookat"]),
            "distance": float(DEFAULT_HOME_CAMERA["distance"]),
            "azimuth": float(DEFAULT_HOME_CAMERA["azimuth"]),
            "elevation": float(DEFAULT_HOME_CAMERA["elevation"]),
        }
        self.on_camera = on_camera
        self.pose = pose

        self.server = viser.ViserServer(host="127.0.0.1", port=int(port), label="Galbot G1 Station", verbose=False)
        self.server.gui.configure_theme(dark_mode=False, show_logo=False, show_share_button=False)
        self.port: int = int(self.server.get_port())

        self.ground = np.full((8, 8, 3), GROUND_RGB, dtype=np.uint8)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.body_handles: dict[int, Any] = {}
        self.lines: list[Any] = []
        self.mark: Any = None
        self.aimed: float = 0.0

        self.shown: int = 0
        self.built: int = 0
        self.want: int = 0

        self.guard = threading.Lock()
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="g1-viser-scene")
        self.stop = threading.Event()
        self._last_body_pose: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        @self.server.on_client_connect
        def _on_connect(client):
            self._aim_client(client)

            @client.camera.on_update
            def _on_cam(cam):
                if self.on_camera is None or time.monotonic() - self.aimed < 0.5:
                    return
                c = camera_from_pose(np.asarray(cam.position, dtype=float), np.asarray(cam.look_at, dtype=float))
                if any(abs(a - b) > 1e-4 for a, b in zip(self._flat(c), self._flat(self.camera))):
                    self.camera = c
                    self.on_camera(c)

        if self.pose is not None:
            threading.Thread(target=self._poses, name="g1-viser-pose", daemon=True).start()

    @staticmethod
    def _flat(c: dict[str, Any]) -> list[float]:
        return [float(c["lookat"][0]), float(c["lookat"][1]), float(c["lookat"][2]), float(c["distance"]), float(c["azimuth"]), float(c["elevation"])]

    def _aim_client(self, client: Any) -> None:
        pos, _, _ = camera_basis(self.camera)
        self.aimed = time.monotonic()
        client.camera.up_direction = (0.0, 0.0, 1.0)
        client.camera.position = tuple(float(x) for x in pos)
        client.camera.look_at = tuple(float(x) for x in self.camera["lookat"])

    def aim(self, camera: dict[str, Any]) -> None:
        self.camera = dict(camera)
        for client in self.server.get_clients().values():
            self._aim_client(client)

    def state(self) -> dict[str, int]:
        return {"scene": int(self.shown), "built": int(self.built)}

    def show(
        self,
        model: mujoco.MjModel,
        data: Any,
        number: int,
        done: Callable[[], None] | None = None,
    ) -> Future:
        pose = _extract_pose_array(data)
        self.want = int(number)
        return self.pool.submit(self._show, model, pose, int(number), done)

    def _apply_pose_to_data(self, model: mujoco.MjModel, data: mujoco.MjData, pose: np.ndarray) -> None:
        nq = int(model.nq)
        nm = int(model.nmocap)
        data.qpos[:] = pose[:nq]
        if nm > 0:
            data.mocap_pos[:] = pose[nq : nq + 3 * nm].reshape(nm, 3)
            data.mocap_quat[:] = pose[nq + 3 * nm : nq + 7 * nm].reshape(nm, 4)
        mujoco.mj_kinematics(model, data)

    def _update_body_handles(self, data: mujoco.MjData, force: bool = False) -> None:
        for body_id, handle in self.body_handles.items():
            pos = np.asarray(data.xpos[body_id], dtype=np.float64)
            quat = np.asarray(data.xquat[body_id], dtype=np.float64)
            if not force and body_id in self._last_body_pose:
                prev_pos, prev_quat = self._last_body_pose[body_id]
                if float(np.max(np.abs(pos - prev_pos))) < 1e-5 and float(np.max(np.abs(quat - prev_quat))) < 1e-5:
                    continue
            handle.position = (float(pos[0]), float(pos[1]), float(pos[2]))
            handle.wxyz = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
            self._last_body_pose[body_id] = (pos.copy(), quat.copy())

    def _build(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.server.scene.reset()
        self.body_handles = {}
        self.lines = []
        self.mark = None
        self._last_body_pose = {}

        self.server.scene.set_background_image(self.ground, format="png")

        # Floor grid for the lowest world plane.
        planes = [int(g) for g in np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE) if model.geom_group[g] < 3]
        world_planes = [g for g in planes if model.geom_bodyid[g] == 0] or planes
        floor_id = min(world_planes, key=lambda g: float(model.geom_pos[g, 2]), default=None)
        if floor_id is not None:
            self.server.scene.add_grid(
                "/fixed_bodies/world/floor",
                infinite_grid=True,
                fade_distance=7.0,
                fade_from="origin",
                plane_color=FLOOR_RGB,
                plane_opacity=1.0,
                cell_color=FLOOR_RGB,
                section_color=FLOOR_RGB,
                cell_thickness=0.0,
                section_thickness=0.0,
                shadow_opacity=SHADOW_FLOOR,
                position=tuple(float(x) for x in model.geom_pos[floor_id]),
                wxyz=tuple(float(x) for x in model.geom_quat[floor_id]),
            )

        tex_cache: dict[int, Image.Image] = {}
        solid_by_body: dict[int, list[trimesh.Trimesh]] = {}
        textured_by_body: dict[int, list[trimesh.Trimesh]] = {}

        for g in range(model.ngeom):
            if int(model.geom_group[g]) == 1 or int(model.geom_group[g]) >= 3:
                continue
            if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue
            gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if gname.startswith("studio_"):
                continue
            mesh, is_tex = _geom_to_trimesh(model, g, tex_cache)
            if mesh is None:
                continue
            bid = int(model.geom_bodyid[g])
            if is_tex:
                textured_by_body.setdefault(bid, []).append(mesh)
            else:
                solid_by_body.setdefault(bid, []).append(mesh)

        body_ids = sorted(set(solid_by_body) | set(textured_by_body))
        for bid in body_ids:
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            pos = tuple(float(x) for x in data.xpos[bid])
            quat = tuple(float(x) for x in data.xquat[bid])
            frame = self.server.scene.add_frame(
                f"/bodies/{bname}",
                show_axes=False,
                position=pos,
                wxyz=quat,
            )
            self.body_handles[bid] = frame
            self._last_body_pose[bid] = (np.asarray(data.xpos[bid], dtype=np.float64).copy(), np.asarray(data.xquat[bid], dtype=np.float64).copy())

            solids = solid_by_body.get(bid)
            if solids:
                merged = solids[0] if len(solids) == 1 else trimesh.util.concatenate(solids)
                self.server.scene.add_mesh_trimesh(f"/bodies/{bname}/solid", merged)

            for idx, tex_mesh in enumerate(textured_by_body.get(bid, ())):
                self.server.scene.add_mesh_trimesh(f"/bodies/{bname}/tex_{idx}", tex_mesh)

    def _mark(self, number: int) -> None:
        if self.mark is not None:
            self.mark.remove()
        self.mark = self.server.scene.add_frame(f"{MARK}{number}", show_axes=False)

    def _show(
        self,
        model: mujoco.MjModel,
        pose: np.ndarray,
        number: int,
        done: Callable[[], None] | None,
    ) -> None:
        if number != self.want:
            return
        try:
            d = mujoco.MjData(model)
            self._apply_pose_to_data(model, d, pose)
            with self.guard, self.server.atomic():
                for handle in self.lines:
                    handle.remove()
                self.lines = []
                if model is not self.model:
                    self.model = None
                    self._build(model, d)
                    self.model = model
                    self.built += 1
                else:
                    self._update_body_handles(d, force=True)
                self.data = d
                self._mark(number)
            self.server.flush()
            self.shown = number
        except Exception as exc:
            print(f"[g1_station] viser view: {type(exc).__name__}: {exc}"[:300], flush=True)
        if done is not None:
            done()

    def _poses(self) -> None:
        last_pose: np.ndarray | None = None
        while not self.stop.wait(1.0 / 30.0):
            if self.model is None or not self.server.get_clients():
                last_pose = None
                continue
            try:
                model, raw_pose = self.pose()
            except Exception:
                continue
            if model is not self.model or raw_pose is None:
                continue
            pose = _extract_pose_array(raw_pose)
            if last_pose is not None and len(last_pose) == len(pose) and float(np.max(np.abs(pose - last_pose), initial=0.0)) < 2e-4:
                continue
            if not self.guard.acquire(blocking=False):
                continue
            try:
                if model is self.model and self.data is not None:
                    self._apply_pose_to_data(model, self.data, pose)
                    with self.server.atomic():
                        self._update_body_handles(self.data, force=False)
                    last_pose = pose.copy()
            except Exception as exc:
                print(f"[g1_station] viser pose: {type(exc).__name__}: {exc}"[:300], flush=True)
            finally:
                self.guard.release()

    def predictions(
        self,
        actions: np.ndarray | None,
        anchor20: np.ndarray | None,
        delta_t: np.ndarray | None = DELTA_T_DEFAULT,
    ) -> None:
        with self.guard:
            for handle in self.lines:
                handle.remove()
            self.lines = []
            if self.model is None or anchor20 is None or actions is None:
                return
            act = np.asarray(actions, dtype=np.float64)
            if act.size == 0:
                return
            act = act.reshape(-1, 20)
            anc = np.asarray(anchor20, dtype=np.float64).reshape(20)
            dt = DELTA_T_DEFAULT if delta_t is None else np.asarray(delta_t, dtype=np.float64).reshape(3)
            for arm, c in (("left", 0), ("right", 10)):
                pts = chunk_dots(anc[c : c + 3] + act[:, c : c + 3] - dt).astype(np.float32)
                if len(pts):
                    self.lines.append(
                        self.server.scene.add_point_cloud(
                            f"/prediction/{arm}",
                            points=pts,
                            colors=CHUNK_RGB,
                            point_size=0.007,
                            point_shape="circle",
                            point_shading="flat",
                        )
                    )

    def clear_predictions(self) -> None:
        with self.guard:
            for handle in self.lines:
                handle.remove()
            self.lines = []

    def close(self) -> None:
        self.stop.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.server.stop()
