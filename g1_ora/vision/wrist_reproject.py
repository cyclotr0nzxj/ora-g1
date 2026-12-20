"""Depth-based rigid view reprojection from Galbot G1 D405 to YAM D405 wrist camera pose.

Maps a 640x360 G1 wrist RGB + depth (meters) frame into the virtual YAM wrist
camera frame (640x360, fovy=58 deg) using vectorized NumPy point-cloud
unprojection, an exact IEEE-754 uint64-packed Z-buffer forward splat, and
lightweight masked OpenCV box-filter hole filling.

Coordinate conventions (OpenCV optical frame for both cameras):
  +X right, +Y down, +Z forward (optical axis).

MuJoCo frame mapping verified directly against both models AND live G1
``get_calibration()`` extrinsics:
  * G1 ``left/right_wrist_camera_link`` -> optical frame:
      R_OPTICAL_FROM_G1_LINK = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
      (X_cv = +Y_link, Y_cv = -X_link, Z_cv = +Z_link; matches live robot
       ``left/right_arm_camera_color_optical_frame`` to ~1 deg.)
  * YAM ``left/right`` MuJoCo camera -> optical frame:
      R_OPTICAL_FROM_MJ_CAM = diag(1, -1, -1)
  * G1 grasp frame (aligned with YAM ``left/right_grasp_site``):
      p_grasp = p_tcp + R_tcp @ T_TCP_TO_GRASP_OFFSET  ([0.026, 0, 0])
      R_grasp = R_tcp @ R_G1_TCP_FROM_YAM_GRASP
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import numpy.typing as npt

from g1_ora.kinematics.frame_align import R_G1_TCP_FROM_YAM_GRASP, T_TCP_TO_GRASP_OFFSET
from g1_ora.kinematics.ik_7dof import DEFAULT_G1_XML, G1_HOME_Q16

DEFAULT_YAM_XML = Path("Ora/serving/sglang/omni_yam/data/mujoco/yam/yam_box_visual.xml")

DEFAULT_WRIST_WIDTH = 640
DEFAULT_WRIST_HEIGHT = 360
DEFAULT_WRIST_FOVY_DEG = 58.0

# Maps G1 wrist_camera_link body frame (+X up, +Y right, +Z forward) to
# OpenCV optical frame (+X right, +Y down, +Z forward).
R_G1_LINK_TO_OPTICAL: np.ndarray = np.array(
    [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Maps MuJoCo camera frame (+X right, +Y up, -Z forward) to OpenCV optical frame.
R_MJ_CAM_TO_OPTICAL: np.ndarray = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

_SENTINEL_U64 = np.uint64(0xFFFFFFFFFFFFFFFF)
_LOW32_MASK_U64 = np.uint64(0xFFFFFFFF)
_SHIFT32_U64 = np.uint64(32)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics in OpenCV optical frame."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fovy(
        cls,
        width: int = DEFAULT_WRIST_WIDTH,
        height: int = DEFAULT_WRIST_HEIGHT,
        fovy_deg: float = DEFAULT_WRIST_FOVY_DEG,
        cx: float | None = None,
        cy: float | None = None,
    ) -> CameraIntrinsics:
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions ({width}x{height})")
        if not (0.0 < fovy_deg < 180.0):
            raise ValueError(f"fovy_deg must be in (0, 180), got {fovy_deg}")
        fy = (height / 2.0) / float(np.tan(np.radians(fovy_deg) / 2.0))
        return cls(
            width=int(width),
            height=int(height),
            fx=fy,
            fy=fy,
            cx=(width / 2.0) if cx is None else float(cx),
            cy=(height / 2.0) if cy is None else float(cy),
        )

    @classmethod
    def from_matrix(cls, K: npt.ArrayLike, width: int, height: int) -> CameraIntrinsics:
        arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
        return cls(
            width=int(width),
            height=int(height),
            fx=float(arr[0, 0]),
            fy=float(arr[1, 1]),
            cx=float(arr[0, 2]),
            cy=float(arr[1, 2]),
        )

    def as_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def project(self, pts_cam: npt.ArrayLike) -> np.ndarray:
        """Project (..., 3) optical-frame points to (..., 2) pixel coordinates (u, v)."""
        p = np.asarray(pts_cam, dtype=np.float64)
        z = p[..., 2]
        u = self.fx * (p[..., 0] / z) + self.cx
        v = self.fy * (p[..., 1] / z) + self.cy
        return np.stack([u, v], axis=-1)


@dataclass(frozen=True)
class WristReprojectTransform:
    """Rigid transform bundle between G1 and YAM wrist optical frames."""

    side: str
    T_grasp_from_g1_cam: np.ndarray
    T_grasp_from_yam_cam: np.ndarray
    T_yam_cam_from_g1_cam: np.ndarray
    g1_cam_to_grasp_m: float
    yam_cam_to_grasp_m: float
    optical_axis_tilt_diff_deg: float
    baseline_m: float
    grasp_uv_g1: Tuple[float, float]
    grasp_uv_yam: Tuple[float, float]

    def summary(self) -> dict[str, object]:
        return {
            "side": self.side,
            "g1_cam_to_grasp_cm": round(self.g1_cam_to_grasp_m * 100.0, 3),
            "yam_cam_to_grasp_cm": round(self.yam_cam_to_grasp_m * 100.0, 3),
            "baseline_cm": round(self.baseline_m * 100.0, 3),
            "optical_axis_tilt_diff_deg": round(self.optical_axis_tilt_diff_deg, 3),
            "grasp_uv_g1": (round(self.grasp_uv_g1[0], 2), round(self.grasp_uv_g1[1], 2)),
            "grasp_uv_yam": (round(self.grasp_uv_yam[0], 2), round(self.grasp_uv_yam[1], 2)),
        }


@dataclass
class ReprojectResult:
    """Output of a single frame reprojection."""

    rgb: np.ndarray
    depth: np.ndarray
    valid_mask: np.ndarray
    hole_ratio: float
    in_frustum_hole_ratio: float
    frustum_coverage: float


def _build_transform(
    side: str,
    T_grasp_from_g1_cam: np.ndarray,
    T_grasp_from_yam_cam: np.ndarray,
    intrinsics: CameraIntrinsics | None = None,
) -> WristReprojectTransform:
    cam_k = CameraIntrinsics.from_fovy() if intrinsics is None else intrinsics
    T_g1 = np.asarray(T_grasp_from_g1_cam, dtype=np.float64).reshape(4, 4)
    T_y = np.asarray(T_grasp_from_yam_cam, dtype=np.float64).reshape(4, 4)
    T_y_from_g1 = np.linalg.inv(T_y) @ T_g1

    p_g_in_g1 = np.linalg.inv(T_g1)[:3, 3]
    p_g_in_y = np.linalg.inv(T_y)[:3, 3]
    uv_g1 = cam_k.project(p_g_in_g1)
    uv_y = cam_k.project(p_g_in_y)

    cos_tilt = float(np.clip(np.dot(T_g1[:3, 2], T_y[:3, 2]), -1.0, 1.0))
    tilt_deg = float(np.degrees(np.arccos(cos_tilt)))

    return WristReprojectTransform(
        side=side,
        T_grasp_from_g1_cam=T_g1,
        T_grasp_from_yam_cam=T_y,
        T_yam_cam_from_g1_cam=T_y_from_g1,
        g1_cam_to_grasp_m=float(np.linalg.norm(p_g_in_g1)),
        yam_cam_to_grasp_m=float(np.linalg.norm(p_g_in_y)),
        optical_axis_tilt_diff_deg=tilt_deg,
        baseline_m=float(np.linalg.norm(T_y_from_g1[:3, 3])),
        grasp_uv_g1=(float(uv_g1[0]), float(uv_g1[1])),
        grasp_uv_yam=(float(uv_y[0]), float(uv_y[1])),
    )


def _pose_xyzw_to_mat(pose_xyzw: npt.ArrayLike) -> np.ndarray:
    p = np.asarray(pose_xyzw, dtype=np.float64).reshape(7)
    x, y, z, w = p[3], p[4], p[5], p[6]
    n = float(np.sqrt(x * x + y * y + z * z + w * w))
    if n < 1e-12:
        raise ValueError("Quaternion norm too small")
    x, y, z, w = x / n, y / n, z / n, w / n
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    T[:3, 3] = p[:3]
    return T


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    repo_root = Path(__file__).resolve().parents[2]
    cand = repo_root / p
    if cand.exists():
        return cand
    return p


@lru_cache(maxsize=8)
def _load_mujoco_relative_transforms(
    side: str,
    g1_xml_str: str,
    yam_xml_str: str,
) -> Tuple[np.ndarray, np.ndarray]:
    import mujoco

    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")

    # 1. G1: T_grasp_from_g1_cam in YAM-aligned grasp frame
    m_g1 = mujoco.MjModel.from_xml_path(g1_xml_str)
    d_g1 = mujoco.MjData(m_g1)
    # Apply G1_HOME_Q16 on arm joints (relative transform is rigid / joint-independent!)
    for idx, jname in enumerate(f"{side}_arm_joint{i}" for i in range(1, 8)):
        offset = 0 if side == "left" else 8
        adr = int(m_g1.jnt_qposadr[m_g1.joint(jname).id])
        d_g1.qpos[adr] = float(G1_HOME_Q16[offset + idx])
    mujoco.mj_forward(m_g1, d_g1)

    cam_bid = int(m_g1.body(f"{side}_wrist_camera_link").id)
    tcp_bid = int(m_g1.body(f"{side}_gripper_tcp_link").id)
    p_g1_cam = d_g1.xpos[cam_bid]
    R_g1_cam = d_g1.xmat[cam_bid].reshape(3, 3) @ R_G1_LINK_TO_OPTICAL
    p_tcp = d_g1.xpos[tcp_bid]
    R_tcp = d_g1.xmat[tcp_bid].reshape(3, 3)
    p_g1_grasp = p_tcp + R_tcp @ T_TCP_TO_GRASP_OFFSET
    R_g1_grasp = R_tcp @ R_G1_TCP_FROM_YAM_GRASP

    T_grasp_g1_cam = np.eye(4, dtype=np.float64)
    T_grasp_g1_cam[:3, :3] = R_g1_grasp.T @ R_g1_cam
    T_grasp_g1_cam[:3, 3] = R_g1_grasp.T @ (p_g1_cam - p_g1_grasp)

    # 2. YAM: T_grasp_from_yam_cam
    m_y = mujoco.MjModel.from_xml_path(yam_xml_str)
    d_y = mujoco.MjData(m_y)
    mujoco.mj_resetDataKeyframe(m_y, d_y, 0)
    mujoco.mj_forward(m_y, d_y)

    ycam_id = int(m_y.camera(side).id)
    ysite_id = int(m_y.site(f"{side}_grasp_site").id)
    p_y_cam = d_y.cam_xpos[ycam_id]
    R_y_cam = d_y.cam_xmat[ycam_id].reshape(3, 3) @ R_MJ_CAM_TO_OPTICAL
    p_y_grasp = d_y.site_xpos[ysite_id]
    R_y_grasp = d_y.site_xmat[ysite_id].reshape(3, 3)

    T_grasp_y_cam = np.eye(4, dtype=np.float64)
    T_grasp_y_cam[:3, :3] = R_y_grasp.T @ R_y_cam
    T_grasp_y_cam[:3, 3] = R_y_grasp.T @ (p_y_cam - p_y_grasp)

    return T_grasp_g1_cam, T_grasp_y_cam


def derive_g1_to_yam_transform(
    side: str = "left",
    *,
    g1_xml: str | Path = DEFAULT_G1_XML,
    yam_xml: str | Path = DEFAULT_YAM_XML,
    intrinsics: CameraIntrinsics | None = None,
) -> WristReprojectTransform:
    """Derive exact rigid ``T_yam_cam_from_g1_cam`` directly from G1 and YAM MJCF models."""
    g1_path = _resolve_repo_path(g1_xml)
    yam_path = _resolve_repo_path(yam_xml)
    if not g1_path.exists():
        raise FileNotFoundError(f"G1 MJCF not found: {g1_path}")
    if not yam_path.exists():
        raise FileNotFoundError(f"YAM MJCF not found: {yam_path}")
    T_g1, T_y = _load_mujoco_relative_transforms(side, str(g1_path), str(yam_path))
    return _build_transform(side, T_g1.copy(), T_y.copy(), intrinsics=intrinsics)


def derive_transform_from_hpu_extrinsic(
    side: str,
    g1_cam_extrinsic_base_xyzw: npt.ArrayLike,
    p_tcp_base: npt.ArrayLike,
    R_tcp_base: npt.ArrayLike,
    *,
    yam_xml: str | Path = DEFAULT_YAM_XML,
    intrinsics: CameraIntrinsics | None = None,
) -> WristReprojectTransform:
    """Compute ``T_yam_cam_from_g1_cam`` using real robot calibrated camera extrinsic + TCP FK."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    T_base_g1_cam = _pose_xyzw_to_mat(g1_cam_extrinsic_base_xyzw)
    R_tcp = np.asarray(R_tcp_base, dtype=np.float64).reshape(3, 3)
    p_tcp = np.asarray(p_tcp_base, dtype=np.float64).reshape(3)
    p_grasp = p_tcp + R_tcp @ T_TCP_TO_GRASP_OFFSET
    R_grasp = R_tcp @ R_G1_TCP_FROM_YAM_GRASP

    T_grasp_g1_cam = np.eye(4, dtype=np.float64)
    T_grasp_g1_cam[:3, :3] = R_grasp.T @ T_base_g1_cam[:3, :3]
    T_grasp_g1_cam[:3, 3] = R_grasp.T @ (T_base_g1_cam[:3, 3] - p_grasp)

    yam_path = _resolve_repo_path(yam_xml)
    _, T_y = _load_mujoco_relative_transforms(side, str(_resolve_repo_path(DEFAULT_G1_XML)), str(yam_path))
    return _build_transform(side, T_grasp_g1_cam, T_y.copy(), intrinsics=intrinsics)


class WristReprojector:
    """Fast vectorized RGB-D forward-splat reprojector from G1 to virtual YAM wrist camera."""

    def __init__(
        self,
        T_yam_cam_from_g1_cam: npt.ArrayLike,
        src_intrinsics: CameraIntrinsics | None = None,
        dst_intrinsics: CameraIntrinsics | None = None,
        *,
        min_depth_m: float = 0.03,
        max_depth_m: float = 2.0,
        min_dst_z_m: float = 0.02,
        splat_size: int = 2,
        hole_fill_radius: int = 3,
        bg_color: Tuple[int, int, int] = (0, 0, 0),
    ) -> None:
        T = np.asarray(T_yam_cam_from_g1_cam, dtype=np.float64).reshape(4, 4)
        if not np.all(np.isfinite(T)):
            raise ValueError("T_yam_cam_from_g1_cam must contain only finite values")
        if splat_size not in (1, 2):
            raise ValueError(f"splat_size must be 1 or 2, got {splat_size}")
        if hole_fill_radius < 0 or (hole_fill_radius > 0 and hole_fill_radius % 2 == 0):
            raise ValueError(f"hole_fill_radius must be 0 or a positive odd int, got {hole_fill_radius}")
        if min_depth_m <= 0.0 or max_depth_m <= min_depth_m:
            raise ValueError(f"Invalid depth range [{min_depth_m}, {max_depth_m}]")

        self.T = T.copy()
        self._R = np.ascontiguousarray(T[:3, :3], dtype=np.float32)
        self._t = np.ascontiguousarray(T[:3, 3], dtype=np.float32)
        self.src = CameraIntrinsics.from_fovy() if src_intrinsics is None else src_intrinsics
        self.dst = CameraIntrinsics.from_fovy() if dst_intrinsics is None else dst_intrinsics
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.min_dst_z_m = float(min_dst_z_m)
        self.splat_size = int(splat_size)
        self.hole_fill_radius = int(hole_fill_radius)
        self.bg_color = tuple(int(c) for c in bg_color)

        # Precompute flat normalized source rays (float32, cache-friendly).
        us = np.arange(self.src.width, dtype=np.float32)
        vs = np.arange(self.src.height, dtype=np.float32)
        u_grid, v_grid = np.meshgrid(us, vs)
        self._xn = ((u_grid - np.float32(self.src.cx)) / np.float32(self.src.fx)).ravel()
        self._yn = ((v_grid - np.float32(self.src.cy)) / np.float32(self.src.fy)).ravel()

        self._dst_n = self.dst.width * self.dst.height
        self._zbuf = np.empty(self._dst_n, dtype=np.uint64)
        self._dst_fx = np.float32(self.dst.fx)
        self._dst_fy = np.float32(self.dst.fy)
        self._dst_cx = np.float32(self.dst.cx)
        self._dst_cy = np.float32(self.dst.cy)
        self._dst_w = int(self.dst.width)
        self._dst_h = int(self.dst.height)
        self._src_n = self.src.width * self.src.height

    @classmethod
    def from_mujoco(
        cls,
        side: str = "left",
        *,
        g1_xml: str | Path = DEFAULT_G1_XML,
        yam_xml: str | Path = DEFAULT_YAM_XML,
        src_intrinsics: CameraIntrinsics | None = None,
        dst_intrinsics: CameraIntrinsics | None = None,
        **kwargs: object,
    ) -> Tuple[WristReprojector, WristReprojectTransform]:
        dst_k = CameraIntrinsics.from_fovy() if dst_intrinsics is None else dst_intrinsics
        src_k = dst_k if src_intrinsics is None else src_intrinsics
        tf = derive_g1_to_yam_transform(side, g1_xml=g1_xml, yam_xml=yam_xml, intrinsics=dst_k)
        return cls(tf.T_yam_cam_from_g1_cam, src_intrinsics=src_k, dst_intrinsics=dst_k, **kwargs), tf  # type: ignore[arg-type]

    def reproject(
        self,
        rgb: npt.NDArray[np.uint8],
        depth_m: npt.ArrayLike,
        *,
        depth_scale: float = 1.0,
        exclude_mask: npt.NDArray[np.bool_] | None = None,
    ) -> ReprojectResult:
        """Reproject one G1 RGB-D frame into the virtual YAM wrist view.

        Args:
            rgb: ``(H, W, 3)`` uint8 image (RGB or BGR; channel order is preserved).
            depth_m: ``(H, W)`` depth map in meters (or raw units scaled by ``depth_scale``).
            depth_scale: Multiplier converting ``depth_m`` to meters (e.g. ``0.001`` for mm).
            exclude_mask: Optional ``(H, W)`` bool mask; ``True`` pixels are excluded
                (e.g., G1 gripper body mask or caller-filtered noise).
        """
        src_h, src_w = self.src.height, self.src.width
        if rgb.shape[:2] != (src_h, src_w) or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected rgb shape ({src_h}, {src_w}, 3), got {rgb.shape}")
        depth_arr = np.asarray(depth_m)
        if depth_arr.shape != (src_h, src_w):
            raise ValueError(f"Expected depth shape ({src_h}, {src_w}), got {depth_arr.shape}")

        if depth_arr.dtype != np.float32:
            d = depth_arr.astype(np.float32, copy=False)
        else:
            d = depth_arr
        if depth_scale != 1.0:
            d = d * np.float32(depth_scale)

        d_flat = d.ravel()
        valid_src = np.isfinite(d_flat) & (d_flat >= np.float32(self.min_depth_m)) & (d_flat <= np.float32(self.max_depth_m))
        if exclude_mask is not None:
            if exclude_mask.shape != (src_h, src_w):
                raise ValueError(f"Expected exclude_mask shape ({src_h}, {src_w}), got {exclude_mask.shape}")
            valid_src &= ~exclude_mask.ravel()

        dst_h, dst_w, dst_n = self._dst_h, self._dst_w, self._dst_n
        out_rgb = np.empty((dst_h, dst_w, 3), dtype=np.uint8)
        out_rgb[..., 0] = self.bg_color[0]
        out_rgb[..., 1] = self.bg_color[1]
        out_rgb[..., 2] = self.bg_color[2]
        out_depth = np.zeros((dst_h, dst_w), dtype=np.float32)

        src_indices = np.flatnonzero(valid_src)
        if src_indices.size == 0:
            return ReprojectResult(
                rgb=out_rgb,
                depth=out_depth,
                valid_mask=np.zeros((dst_h, dst_w), dtype=np.bool_),
                hole_ratio=1.0,
                in_frustum_hole_ratio=0.0,
                frustum_coverage=0.0,
            )

        z = d_flat[src_indices]
        x = self._xn[src_indices] * z
        y = self._yn[src_indices] * z

        R, t = self._R, self._t
        Z = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z + t[2]
        mz = Z > np.float32(self.min_dst_z_m)
        if not np.any(mz):
            return ReprojectResult(
                rgb=out_rgb,
                depth=out_depth,
                valid_mask=np.zeros((dst_h, dst_w), dtype=np.bool_),
                hole_ratio=1.0,
                in_frustum_hole_ratio=0.0,
                frustum_coverage=0.0,
            )

        x, y, z, Z = x[mz], y[mz], z[mz], Z[mz]
        src_indices = src_indices[mz]
        inv_z = np.float32(1.0) / Z
        X = R[0, 0] * x + R[0, 1] * y + R[0, 2] * z + t[0]
        Y = R[1, 0] * x + R[1, 1] * y + R[1, 2] * z + t[1]

        if self.splat_size == 2:
            u = (X * inv_z * self._dst_fx + self._dst_cx).astype(np.int32)
            v = (Y * inv_z * self._dst_fy + self._dst_cy).astype(np.int32)
            inb = (u >= 0) & (u < dst_w - 1) & (v >= 0) & (v < dst_h - 1)
        else:
            u = np.rint(X * inv_z * self._dst_fx + self._dst_cx).astype(np.int32)
            v = np.rint(Y * inv_z * self._dst_fy + self._dst_cy).astype(np.int32)
            inb = (u >= 0) & (u < dst_w) & (v >= 0) & (v < dst_h)

        if not np.any(inb):
            return ReprojectResult(
                rgb=out_rgb,
                depth=out_depth,
                valid_mask=np.zeros((dst_h, dst_w), dtype=np.bool_),
                hole_ratio=1.0,
                in_frustum_hole_ratio=0.0,
                frustum_coverage=0.0,
            )

        u = u[inb]
        v = v[inb]
        Z = Z[inb].astype(np.float32, copy=False)
        src_u64 = src_indices[inb].astype(np.uint64)

        # Positive finite IEEE-754 float32 bit patterns preserve exact numeric order as uint32!
        z_bits = Z.view(np.uint32).astype(np.uint64)
        packed = (z_bits << _SHIFT32_U64) | src_u64

        zbuf = self._zbuf
        zbuf.fill(_SENTINEL_U64)
        base = v * dst_w + u
        if self.splat_size == 2:
            np.minimum.at(zbuf, base, packed)
            np.minimum.at(zbuf, base + 1, packed)
            np.minimum.at(zbuf, base + dst_w, packed)
            np.minimum.at(zbuf, base + dst_w + 1, packed)
        else:
            np.minimum.at(zbuf, base, packed)

        valid_flat = zbuf != _SENTINEL_U64
        win_vals = zbuf[valid_flat]
        win_src = (win_vals & _LOW32_MASK_U64).astype(np.intp)
        win_z = (win_vals >> _SHIFT32_U64).astype(np.uint32).view(np.float32)

        out_rgb_flat = out_rgb.reshape(dst_n, 3)
        out_rgb_flat[valid_flat] = rgb.reshape(self._src_n, 3)[win_src]
        out_depth.ravel()[valid_flat] = win_z
        valid_2d = valid_flat.reshape(dst_h, dst_w)

        # Estimate convex footprint (in-frustum area) via morphological close with small kernel
        # so we can distinguish internal crack holes from out-of-frustum regions.
        raw_valid_u8 = valid_2d.astype(np.uint8)
        if np.any(valid_2d):
            frustum_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
            in_frustum = cv2.morphologyEx(raw_valid_u8, cv2.MORPH_CLOSE, frustum_kernel) > 0
        else:
            in_frustum = valid_2d

        if self.hole_fill_radius > 0 and not np.all(valid_2d):
            k = self.hole_fill_radius
            w_f = valid_2d.astype(np.float32)
            num_rgb = cv2.boxFilter(
                out_rgb.astype(np.float32) * w_f[:, :, None], -1, (k, k), normalize=False
            )
            num_d = cv2.boxFilter(out_depth, -1, (k, k), normalize=False)
            den = cv2.boxFilter(w_f, -1, (k, k), normalize=False)
            can_fill = (~valid_2d) & (den > 0.5)
            if np.any(can_fill):
                inv_den = 1.0 / den[can_fill]
                out_rgb[can_fill] = np.clip(num_rgb[can_fill] * inv_den[:, None], 0.0, 255.0).astype(np.uint8)
                out_depth[can_fill] = num_d[can_fill] * inv_den
                valid_2d = valid_2d | can_fill

        hole_ratio = 1.0 - float(valid_2d.mean())
        in_frustum_area = int(in_frustum.sum())
        if in_frustum_area > 0:
            in_frustum_holes = int((in_frustum & ~valid_2d).sum())
            in_frustum_hole_ratio = in_frustum_holes / float(in_frustum_area)
            frustum_coverage = in_frustum_area / float(dst_n)
        else:
            in_frustum_hole_ratio = 0.0
            frustum_coverage = 0.0

        return ReprojectResult(
            rgb=out_rgb,
            depth=out_depth,
            valid_mask=valid_2d,
            hole_ratio=hole_ratio,
            in_frustum_hole_ratio=in_frustum_hole_ratio,
            frustum_coverage=frustum_coverage,
        )


def benchmark_reprojector(
    reprojector: WristReprojector,
    rgb: npt.NDArray[np.uint8] | None = None,
    depth_m: npt.NDArray[np.float32] | None = None,
    *,
    iters: int = 50,
    warmup: int = 10,
) -> dict[str, float]:
    """Benchmark single-frame reprojection latency on the current CPU."""
    import time

    h, w = reprojector.src.height, reprojector.src.width
    if rgb is None:
        rgb = np.random.default_rng(0).integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    if depth_m is None:
        depth_m = np.full((h, w), 0.30, dtype=np.float32)
        depth_m[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = 0.21

    for _ in range(warmup):
        res = reprojector.reproject(rgb, depth_m)
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        res = reprojector.reproject(rgb, depth_m)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "hole_ratio": res.hole_ratio,
        "in_frustum_hole_ratio": res.in_frustum_hole_ratio,
        "frustum_coverage": res.frustum_coverage,
    }
