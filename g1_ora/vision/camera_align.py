"""Head fisheye undistort/tilt rectification, wrist alignment, and camera pipeline for G1."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from g1_ora.config.loader import StationConfig

_DEFAULT_K: list[list[float]] = [
    [486.25, 0.0, 652.13],
    [0.0, 486.26, 480.43],
    [0.0, 0.0, 1.0],
]
_DEFAULT_D: list[float] = [0.2353, -0.0098, -0.1236, 0.0452]
_VALID_ROTATIONS = frozenset({0, 90, 180, 270})


def _rotation_x(angle_deg: float) -> np.ndarray:
    a = math.radians(float(angle_deg))
    c = math.cos(a)
    s = math.sin(a)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ],
        dtype=np.float64,
    )


def _pinhole_matrix(
    f_new: float,
    out_size: tuple[int, int],
    cx_new: float | None = None,
    cy_new: float | None = None,
) -> np.ndarray:
    w, h = int(out_size[0]), int(out_size[1])
    f = float(f_new)
    cx = (w / 2.0) if cx_new is None else float(cx_new)
    cy = (h / 2.0) if cy_new is None else float(cy_new)
    if not (np.isfinite(cx) and np.isfinite(cy)):
        raise ValueError(f"cx_new and cy_new must be finite, got ({cx_new}, {cy_new})")
    return np.array(
        [
            [f, 0.0, cx],
            [0.0, f, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _as_image_uint8(img: npt.ArrayLike) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 image array, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _decode_jpeg_bgr(jpeg_bytes: bytes | bytearray | memoryview) -> np.ndarray:
    buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    if buf.size == 0:
        raise ValueError("Empty JPEG buffer")
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode JPEG bytes")
    return bgr


def _center_crop_resize(img: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    out_w, out_h = int(out_size[0]), int(out_size[1])
    in_h, in_w = img.shape[:2]
    if in_w == out_w and in_h == out_h:
        return img

    target_aspect = out_w / float(out_h)
    src_aspect = in_w / float(in_h)
    if src_aspect > target_aspect:
        crop_w = max(1, int(round(in_h * target_aspect)))
        x0 = (in_w - crop_w) // 2
        img = img[:, x0 : x0 + crop_w]
    elif src_aspect < target_aspect:
        crop_h = max(1, int(round(in_w / target_aspect)))
        y0 = (in_h - crop_h) // 2
        img = img[y0 : y0 + crop_h, :]

    interp = cv2.INTER_AREA if (img.shape[1] >= out_w and img.shape[0] >= out_h) else cv2.INTER_LINEAR
    return cv2.resize(img, (out_w, out_h), interpolation=interp)


@dataclass
class HeadFisheyeCalib:
    """Phase 0 Galbot G1 head fisheye calibration and target pinhole rectification."""

    K: np.ndarray = field(default_factory=lambda: np.array(_DEFAULT_K, dtype=np.float64))
    D: np.ndarray = field(default_factory=lambda: np.array(_DEFAULT_D, dtype=np.float64))
    src_size: tuple[int, int] = (1280, 992)
    f_new: float = 649.46
    tilt_down_deg: float = 25.0
    out_size: tuple[int, int] = (960, 540)
    cx_new: float | None = None
    cy_new: float | None = None

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float64).copy()
        self.D = np.asarray(self.D, dtype=np.float64).reshape(4).copy()
        self.src_size = (int(self.src_size[0]), int(self.src_size[1]))
        self.out_size = (int(self.out_size[0]), int(self.out_size[1]))
        self.f_new = float(self.f_new)
        self.tilt_down_deg = float(self.tilt_down_deg)
        self.cx_new = None if self.cx_new is None else float(self.cx_new)
        self.cy_new = None if self.cy_new is None else float(self.cy_new)
        if self.K.shape != (3, 3):
            raise ValueError(f"K must have shape (3, 3), got {self.K.shape}")
        if not (np.all(np.isfinite(self.K)) and np.all(np.isfinite(self.D))):
            raise ValueError("K and D must be finite")
        if self.src_size[0] <= 0 or self.src_size[1] <= 0:
            raise ValueError(f"src_size must be positive, got {self.src_size}")
        if self.out_size[0] <= 0 or self.out_size[1] <= 0:
            raise ValueError(f"out_size must be positive, got {self.out_size}")
        if not np.isfinite(self.f_new) or self.f_new <= 0.0:
            raise ValueError(f"f_new must be finite and positive, got {self.f_new}")
        if not np.isfinite(self.tilt_down_deg):
            raise ValueError(f"tilt_down_deg must be finite, got {self.tilt_down_deg}")
        if self.cx_new is not None and not np.isfinite(self.cx_new):
            raise ValueError(f"cx_new must be finite, got {self.cx_new}")
        if self.cy_new is not None and not np.isfinite(self.cy_new):
            raise ValueError(f"cy_new must be finite, got {self.cy_new}")


def build_head_rectify_maps(
    K: npt.ArrayLike,
    D: npt.ArrayLike,
    f_new: float = 649.46,
    tilt_down_deg: float = 25.0,
    out_size: tuple[int, int] = (960, 540),
    cx_new: float | None = None,
    cy_new: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ``CV_16SC2`` fisheye undistort+tilt rectification maps for ``cv2.remap``."""
    K_arr = np.asarray(K, dtype=np.float64)
    D_arr = np.asarray(D, dtype=np.float64).reshape(4)
    if K_arr.shape != (3, 3):
        raise ValueError(f"K must have shape (3, 3), got {K_arr.shape}")
    out_w, out_h = int(out_size[0]), int(out_size[1])
    if out_w <= 0 or out_h <= 0:
        raise ValueError(f"out_size must be positive, got {out_size}")
    if not np.isfinite(f_new) or float(f_new) <= 0.0:
        raise ValueError(f"f_new must be finite and positive, got {f_new}")
    R_rect = _rotation_x(tilt_down_deg)
    K_new = _pinhole_matrix(f_new, (out_w, out_h), cx_new=cx_new, cy_new=cy_new)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K_arr,
        D_arr,
        R_rect,
        K_new,
        (out_w, out_h),
        cv2.CV_16SC2,
    )
    return map1, map2


def rectify_coverage_ratio(
    K: npt.ArrayLike,
    D: npt.ArrayLike,
    f_new: float,
    tilt_down_deg: float,
    src_size: tuple[int, int] = (1280, 992),
    out_size: tuple[int, int] = (960, 540),
    cx_new: float | None = None,
    cy_new: float | None = None,
) -> dict[str, float]:
    """Compute fraction of rectified pixels falling inside the source fisheye image."""
    K_arr = np.asarray(K, dtype=np.float64)
    D_arr = np.asarray(D, dtype=np.float64).reshape(4)
    src_w, src_h = int(src_size[0]), int(src_size[1])
    out_w, out_h = int(out_size[0]), int(out_size[1])
    R_rect = _rotation_x(tilt_down_deg)
    K_new = _pinhole_matrix(f_new, (out_w, out_h), cx_new=cx_new, cy_new=cy_new)
    map_u, map_v = cv2.fisheye.initUndistortRectifyMap(
        K_arr,
        D_arr,
        R_rect,
        K_new,
        (out_w, out_h),
        cv2.CV_32FC1,
    )
    valid = (
        np.isfinite(map_u)
        & np.isfinite(map_v)
        & (map_u >= 0.0)
        & (map_u <= float(src_w - 1))
        & (map_v >= 0.0)
        & (map_v <= float(src_h - 1))
    )
    return {
        "valid_ratio": float(np.mean(valid)),
        "u_min": float(np.nanmin(map_u)),
        "u_max": float(np.nanmax(map_u)),
        "v_min": float(np.nanmin(map_v)),
        "v_max": float(np.nanmax(map_v)),
    }


class HeadCameraAligner:
    """Thread-safe head fisheye undistort + downward tilt rectifier outputting RGB uint8."""

    def __init__(self, calib: HeadFisheyeCalib | None = None) -> None:
        self._lock = threading.RLock()
        self.calib = HeadFisheyeCalib() if calib is None else HeadFisheyeCalib(
            K=calib.K,
            D=calib.D,
            src_size=calib.src_size,
            f_new=calib.f_new,
            tilt_down_deg=calib.tilt_down_deg,
            out_size=calib.out_size,
            cx_new=calib.cx_new,
            cy_new=calib.cy_new,
        )
        self._rebuild_locked()

    def _rebuild_locked(self) -> None:
        c = self.calib
        self._R_rect = _rotation_x(c.tilt_down_deg)
        self._K_new = _pinhole_matrix(c.f_new, c.out_size, cx_new=c.cx_new, cy_new=c.cy_new)
        self._map1, self._map2 = build_head_rectify_maps(
            c.K,
            c.D,
            f_new=c.f_new,
            tilt_down_deg=c.tilt_down_deg,
            out_size=c.out_size,
            cx_new=c.cx_new,
            cy_new=c.cy_new,
        )

    @property
    def K_new(self) -> np.ndarray:
        with self._lock:
            return self._K_new.copy()

    @property
    def R_rect(self) -> np.ndarray:
        with self._lock:
            return self._R_rect.copy()

    def update(
        self,
        f_new: float | None = None,
        tilt_down_deg: float | None = None,
        cx_new: float | None = None,
        cy_new: float | None = None,
    ) -> None:
        """Update target focal length, downward tilt angle, and/or principal point and rebuild maps."""
        with self._lock:
            new_f = self.calib.f_new if f_new is None else float(f_new)
            new_tilt = self.calib.tilt_down_deg if tilt_down_deg is None else float(tilt_down_deg)
            new_cx = self.calib.cx_new if cx_new is None else float(cx_new)
            new_cy = self.calib.cy_new if cy_new is None else float(cy_new)
            if not np.isfinite(new_f) or new_f <= 0.0:
                raise ValueError(f"f_new must be finite and positive, got {new_f}")
            if not np.isfinite(new_tilt):
                raise ValueError(f"tilt_down_deg must be finite, got {new_tilt}")
            if new_cx is not None and not np.isfinite(new_cx):
                raise ValueError(f"cx_new must be finite, got {new_cx}")
            if new_cy is not None and not np.isfinite(new_cy):
                raise ValueError(f"cy_new must be finite, got {new_cy}")
            self.calib.f_new = new_f
            self.calib.tilt_down_deg = new_tilt
            self.calib.cx_new = new_cx
            self.calib.cy_new = new_cy
            self._rebuild_locked()

    def coverage(self) -> dict[str, float]:
        with self._lock:
            c = self.calib
            return rectify_coverage_ratio(
                c.K,
                c.D,
                f_new=c.f_new,
                tilt_down_deg=c.tilt_down_deg,
                src_size=c.src_size,
                out_size=c.out_size,
                cx_new=c.cx_new,
                cy_new=c.cy_new,
            )

    def rectify_bgr(self, raw_bgr: npt.ArrayLike) -> np.ndarray:
        """Rectify a raw fisheye BGR frame and return an RGB uint8 image."""
        bgr = _as_image_uint8(raw_bgr)
        with self._lock:
            map1, map2 = self._map1, self._map2
        rect_bgr = cv2.remap(
            bgr,
            map1,
            map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def rectify_rgb(self, raw_rgb: npt.ArrayLike) -> np.ndarray:
        """Rectify a raw fisheye RGB frame and return an RGB uint8 image."""
        rgb = _as_image_uint8(raw_rgb)
        with self._lock:
            map1, map2 = self._map1, self._map2
        rect_rgb = cv2.remap(
            rgb,
            map1,
            map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        return np.ascontiguousarray(rect_rgb, dtype=np.uint8)

    def rectify_jpeg(self, jpeg_bytes: bytes | bytearray | memoryview) -> np.ndarray:
        """Decode raw fisheye JPEG bytes and return a rectified RGB uint8 image."""
        return self.rectify_bgr(_decode_jpeg_bgr(jpeg_bytes))


class WristCameraAligner:
    """Thread-safe wrist camera rotation and center-crop/resize aligner outputting RGB uint8."""

    def __init__(self, out_size: tuple[int, int] = (640, 360), rotate_deg: int = 0) -> None:
        self._lock = threading.RLock()
        out_w, out_h = int(out_size[0]), int(out_size[1])
        if out_w <= 0 or out_h <= 0:
            raise ValueError(f"out_size must be positive, got {out_size}")
        self.out_size: tuple[int, int] = (out_w, out_h)
        self.rotate_deg: int = 0
        self.update(rotate_deg=rotate_deg)

    def update(self, rotate_deg: int | None = None) -> None:
        if rotate_deg is None:
            return
        deg = int(rotate_deg)
        if deg not in _VALID_ROTATIONS:
            raise ValueError(f"rotate_deg must be one of {sorted(_VALID_ROTATIONS)}, got {rotate_deg!r}")
        with self._lock:
            self.rotate_deg = deg

    def _rotate_and_fit(self, img: np.ndarray, rotate_deg: int, out_size: tuple[int, int]) -> np.ndarray:
        if rotate_deg == 90:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif rotate_deg == 180:
            img = cv2.rotate(img, cv2.ROTATE_180)
        elif rotate_deg == 270:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        img = _center_crop_resize(img, out_size)
        return np.ascontiguousarray(img, dtype=np.uint8)

    def process_bgr(self, raw_bgr: npt.ArrayLike) -> np.ndarray:
        """Convert BGR -> RGB, apply rotation and center-crop/resize to ``out_size``."""
        bgr = _as_image_uint8(raw_bgr)
        with self._lock:
            rot = self.rotate_deg
            out_size = self.out_size
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return self._rotate_and_fit(rgb, rot, out_size)

    def process_rgb(self, raw_rgb: npt.ArrayLike) -> np.ndarray:
        """Apply rotation and center-crop/resize to an RGB frame."""
        rgb = _as_image_uint8(raw_rgb)
        with self._lock:
            rot = self.rotate_deg
            out_size = self.out_size
        return self._rotate_and_fit(rgb, rot, out_size)

    def process_jpeg(self, jpeg_bytes: bytes | bytearray | memoryview) -> np.ndarray:
        """Decode JPEG bytes and return an aligned RGB uint8 image."""
        return self.process_bgr(_decode_jpeg_bgr(jpeg_bytes))


class G1CameraPipeline:
    """Three-camera alignment pipeline (rectified head + two wrist views)."""

    def __init__(
        self,
        head_calib: HeadFisheyeCalib | None = None,
        wrist_out_size: tuple[int, int] = (640, 360),
        left_rotate_deg: int = 0,
        right_rotate_deg: int = 0,
    ) -> None:
        self.top = HeadCameraAligner(head_calib)
        self.left_wrist = WristCameraAligner(out_size=wrist_out_size, rotate_deg=left_rotate_deg)
        self.right_wrist = WristCameraAligner(out_size=wrist_out_size, rotate_deg=right_rotate_deg)

    @classmethod
    def from_config(cls, cfg: StationConfig) -> G1CameraPipeline:
        hc = cfg.head_camera
        wc = cfg.wrist_camera
        calib = HeadFisheyeCalib(
            K=np.array(hc.K, dtype=np.float64),
            D=np.array(hc.D, dtype=np.float64),
            src_size=(hc.width, hc.height),
            f_new=hc.f_new,
            tilt_down_deg=hc.tilt_down_deg,
            out_size=(hc.out_width, hc.out_height),
            cx_new=hc.cx_new,
            cy_new=hc.cy_new,
        )
        return cls(
            head_calib=calib,
            wrist_out_size=(wc.out_width, wc.out_height),
            left_rotate_deg=wc.left_rotate_deg,
            right_rotate_deg=wc.right_rotate_deg,
        )

    def process_jpegs(self, jpegs_3: Sequence[bytes | bytearray | memoryview]) -> list[np.ndarray]:
        """Decode and align ``[top, left_wrist, right_wrist]`` raw JPEG blobs into RGB uint8."""
        if len(jpegs_3) != 3:
            raise ValueError(f"Expected 3 JPEG blobs [top, left_wrist, right_wrist], got {len(jpegs_3)}")
        return [
            self.top.rectify_jpeg(jpegs_3[0]),
            self.left_wrist.process_jpeg(jpegs_3[1]),
            self.right_wrist.process_jpeg(jpegs_3[2]),
        ]

    def set_head_rectify(
        self,
        f_new: float | None = None,
        tilt_down_deg: float | None = None,
        cx_new: float | None = None,
        cy_new: float | None = None,
    ) -> None:
        self.top.update(f_new=f_new, tilt_down_deg=tilt_down_deg, cx_new=cx_new, cy_new=cy_new)

    def set_wrist_rotation(self, left_deg: int | None = None, right_deg: int | None = None) -> None:
        if left_deg is not None:
            self.left_wrist.update(rotate_deg=left_deg)
        if right_deg is not None:
            self.right_wrist.update(rotate_deg=right_deg)

    def project_base_points_to_top(
        self,
        points_base: npt.ArrayLike,
        T_base_from_cam_opt: npt.ArrayLike,
    ) -> np.ndarray:
        """Project 3D points in ``base_link`` into the rectified top image plane.

        Returns an ``(N, 3)`` float64 array with columns ``[u, v, in_bounds]``.
        """
        pts = np.asarray(points_base, dtype=np.float64)
        if pts.ndim == 1 and pts.shape == (3,):
            pts = pts.reshape(1, 3)
        elif pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points_base must have shape (N, 3), got {pts.shape}")

        T = np.asarray(T_base_from_cam_opt, dtype=np.float64)
        if T.shape != (4, 4) or not np.all(np.isfinite(T)):
            raise ValueError(f"T_base_from_cam_opt must be finite with shape (4, 4), got {T.shape}")

        T_cam_from_base = np.linalg.inv(T)
        with self.top._lock:
            R_rect = self.top._R_rect.copy()
            K_new = self.top._K_new.copy()
            out_w, out_h = self.top.calib.out_size

        out = np.full((pts.shape[0], 3), np.nan, dtype=np.float64)
        out[:, 2] = 0.0
        if pts.shape[0] == 0:
            return out

        p_cam = (T_cam_from_base[:3, :3] @ pts.T).T + T_cam_from_base[:3, 3]
        p_rect = (R_rect @ p_cam.T).T

        z = p_rect[:, 2]
        front = np.all(np.isfinite(p_rect), axis=1) & (z > 1e-6)
        if np.any(front):
            fx, fy = K_new[0, 0], K_new[1, 1]
            cx, cy = K_new[0, 2], K_new[1, 2]
            u = fx * (p_rect[front, 0] / z[front]) + cx
            v = fy * (p_rect[front, 1] / z[front]) + cy
            in_bounds = (u >= 0.0) & (u < float(out_w)) & (v >= 0.0) & (v < float(out_h))
            out[front, 0] = u
            out[front, 1] = v
            out[front, 2] = in_bounds.astype(np.float64)
        return out


    def validate_top_projection(self, points_base, pixels, T_base_from_cam_opt):
        """Report held-out landmark pixel residuals for the effective rectified camera."""
        points = np.asarray(points_base, dtype=np.float64)
        measured = np.asarray(pixels, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
            raise ValueError("At least four surveyed 3D landmarks are required")
        if measured.shape != (len(points), 2) or not np.isfinite(points).all() or not np.isfinite(measured).all():
            raise ValueError("Expected finite matching 3D landmarks and 2D pixels")
        projected = self.project_base_points_to_top(points, T_base_from_cam_opt)
        if not np.all(projected[:, 2]):
            raise ValueError("At least one landmark is outside the rectified field of view")
        error = projected[:, :2] - measured
        norm = np.linalg.norm(error, axis=1)
        return {
            "count": len(points),
            "rmse_px": float(np.sqrt(np.mean(norm**2))),
            "max_error_px": float(np.max(norm)),
            "mean_bias_px": error.mean(axis=0).tolist(),
            "predicted_pixels": projected[:, :2].tolist(),
            "residual_pixels": error.tolist(),
            "K_rectified": self.top.K_new.tolist(),
            "R_rectification": self.top.R_rect.tolist(),
            "coverage": self.top.coverage(),
        }
