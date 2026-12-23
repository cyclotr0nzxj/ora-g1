"""JSON configuration loader and dataclasses for the real Galbot G1 station."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent / "g1_station.json"

_VALID_TRACKS = frozenset({"track1", "track2"})
_VALID_ROTATIONS = frozenset({0, 90, 180, 270})


def _default_leg_profiles() -> dict[str, list[float]]:
    return {
        "raised": [0.65, 1.60, 0.95, 0.0, 0.0],
        "low": [0.25, 0.65, 0.40, 0.0, 0.0],
    }


def _default_home_profiles() -> dict[str, list[float]]:
    return {
        "raised": [
            -0.7685, 0.3282, 1.6733, -2.5082, -1.4358, 0.3064, -0.4721, 0.0,
            0.7685, -0.3282, -1.6733, 2.5082, 1.4358, -0.3064, 0.4721, 0.0,
        ],
        "low": [
            0.6836, 0.5786, -0.3484, -2.3402, -2.3019, 0.2900, -0.3508, 0.0,
            -0.6836, -0.5786, 0.3484, 2.3402, 2.3019, -0.2900, 0.3508, 0.0,
        ],
    }


def _default_guardrails() -> dict[str, float]:
    return {
        "z_margin": 0.050,
        "max_tcp_step_m": 0.015,
        "max_joint_step_rad": 0.05,
        "workspace_x_min": 0.22,
        "workspace_x_max": 0.78,
        "workspace_y_abs": 0.58,
        "workspace_z_max": 1.35,
        "torso_x_max": 0.25,
        "torso_y_abs": 0.24,
        "min_inter_arm_dist": 0.08,
        "heartbeat_timeout_s": 0.15,
        "overspeed_rad_s": 3.0,
        "overspeed_duration_s": 0.02,
        "tracking_error_rad": 0.35,
        "tracking_error_duration_s": 0.05,
        "wbc_leg_drift_rad": 0.03,
        "wbc_head_drift_rad": 0.03,
    }


@dataclass
class HeadCameraConfig:
    """Head fisheye camera calibration and rectification target settings."""

    width: int = 1280
    height: int = 992
    K: list[list[float]] = field(
        default_factory=lambda: [
            [486.25, 0.0, 652.13],
            [0.0, 486.26, 480.43],
            [0.0, 0.0, 1.0],
        ]
    )
    D: list[float] = field(default_factory=lambda: [0.2353, -0.0098, -0.1236, 0.0452])
    f_new: float = 649.46
    tilt_down_deg: float = 25.0
    out_width: int = 960
    out_height: int = 540
    cx_new: float | None = None
    cy_new: float | None = None


@dataclass
class WristCameraConfig:
    """Wrist camera resize and rotation alignment settings."""

    out_width: int = 640
    out_height: int = 360
    left_rotate_deg: int = 0
    right_rotate_deg: int = 0


@dataclass
class Track1WbcConfig:
    """Track 1 whole-body control (WBC) frame and drift threshold settings."""

    ee_frames: list[str] = field(
        default_factory=lambda: [
            "left_arm_end_effector_mount_link",
            "right_arm_end_effector_mount_link",
        ]
    )
    reference_frames: list[str] = field(default_factory=lambda: ["world", "world"])
    require_wbc_poses_nonempty: bool = True
    leg_drift_fault_rad: float = 0.03
    head_drift_fault_rad: float = 0.03
    gripper_velocity_mps: float = 0.1
    gripper_effort: float = 10.0
    # Independent tabletop height in SDK world/base_link coordinates (None => fallback to z_table_g1).
    z_table_sdk_m: float | None = None
    # Operator-confirmed SDK mount poses, keyed by leg profile.
    home_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class StationConfig:
    """Complete Galbot G1 real-station configuration backed by stdlib JSON."""

    hpu_url: str = "tcp://192.168.1.88:8780"
    track: str = "track2"
    readonly: bool = True
    leg_profile: str = "raised"
    leg_profiles: dict[str, list[float]] = field(default_factory=_default_leg_profiles)
    head_q: list[float] = field(default_factory=lambda: [0.0, 0.45])
    z_table_g1: float = 0.72
    delta_t: list[float] = field(default_factory=lambda: [-0.10, 0.0, 0.06])
    t_tcp_to_grasp_offset: list[float] = field(default_factory=lambda: [0.026, 0.0, 0.0])
    home_profiles: dict[str, list[float]] = field(default_factory=_default_home_profiles)
    head_camera: HeadCameraConfig = field(default_factory=HeadCameraConfig)
    wrist_camera: WristCameraConfig = field(default_factory=WristCameraConfig)
    track1_wbc: Track1WbcConfig = field(default_factory=Track1WbcConfig)
    guardrails: dict[str, float] = field(default_factory=_default_guardrails)


def _validate_station_config(cfg: StationConfig) -> None:
    if cfg.track not in _VALID_TRACKS:
        raise ValueError(f"track must be one of {sorted(_VALID_TRACKS)}, got {cfg.track!r}")
    if cfg.leg_profile not in cfg.leg_profiles:
        raise ValueError(
            f"leg_profile {cfg.leg_profile!r} missing from leg_profiles {sorted(cfg.leg_profiles)}"
        )
    if cfg.leg_profile not in cfg.home_profiles:
        raise ValueError(
            f"leg_profile {cfg.leg_profile!r} missing from home_profiles {sorted(cfg.home_profiles)}"
        )
    for name, vec in cfg.leg_profiles.items():
        if len(vec) != 5:
            raise ValueError(f"leg_profiles[{name!r}] must have length 5, got {len(vec)}")
    for name, vec in cfg.home_profiles.items():
        if len(vec) != 16:
            raise ValueError(f"home_profiles[{name!r}] must have length 16, got {len(vec)}")
    if len(cfg.head_q) != 2:
        raise ValueError(f"head_q must have length 2, got {len(cfg.head_q)}")
    if len(cfg.delta_t) != 3:
        raise ValueError(f"delta_t must have length 3, got {len(cfg.delta_t)}")
    if len(cfg.t_tcp_to_grasp_offset) != 3:
        raise ValueError(
            f"t_tcp_to_grasp_offset must have length 3, got {len(cfg.t_tcp_to_grasp_offset)}"
        )
    hc = cfg.head_camera
    if hc.width <= 0 or hc.height <= 0 or hc.out_width <= 0 or hc.out_height <= 0:
        raise ValueError("head_camera dimensions must be positive")
    if len(hc.K) != 3 or any(len(row) != 3 for row in hc.K):
        raise ValueError("head_camera.K must be a 3x3 matrix")
    if len(hc.D) != 4:
        raise ValueError(f"head_camera.D must have length 4, got {len(hc.D)}")
    if hc.f_new <= 0.0:
        raise ValueError(f"head_camera.f_new must be positive, got {hc.f_new}")
    if hc.cx_new is not None and not math.isfinite(hc.cx_new):
        raise ValueError(f"head_camera.cx_new must be finite, got {hc.cx_new}")
    if hc.cy_new is not None and not math.isfinite(hc.cy_new):
        raise ValueError(f"head_camera.cy_new must be finite, got {hc.cy_new}")
    wc = cfg.wrist_camera
    if wc.out_width <= 0 or wc.out_height <= 0:
        raise ValueError("wrist_camera output dimensions must be positive")
    if wc.left_rotate_deg not in _VALID_ROTATIONS or wc.right_rotate_deg not in _VALID_ROTATIONS:
        raise ValueError(
            f"wrist_camera rotations must be in {sorted(_VALID_ROTATIONS)}, "
            f"got ({wc.left_rotate_deg}, {wc.right_rotate_deg})"
        )
    wbc = cfg.track1_wbc
    if len(wbc.ee_frames) != 2 or len(wbc.reference_frames) != 2:
        raise ValueError("track1_wbc.ee_frames and reference_frames must each have length 2")
    if wbc.z_table_sdk_m is not None:
        if (
            isinstance(wbc.z_table_sdk_m, bool)
            or not isinstance(wbc.z_table_sdk_m, (int, float))
            or not math.isfinite(float(wbc.z_table_sdk_m))
            or not (0.1 < float(wbc.z_table_sdk_m) < 1.5)
        ):
            raise ValueError(
                f"track1_wbc.z_table_sdk_m must be finite and in (0.1, 1.5), got {wbc.z_table_sdk_m!r}"
            )
    if not isinstance(wbc.home_profiles, dict):
        raise ValueError("track1_wbc.home_profiles must be an object")
    for name, home in wbc.home_profiles.items():
        if name not in cfg.leg_profiles or not isinstance(home, dict):
            raise ValueError(f"Invalid Track 1 Home profile {name!r}")
        for key in ("lee_pose", "ree_pose"):
            pose = home.get(key)
            if (not isinstance(pose, list) or len(pose) != 7
                    or not all(type(x) in (int, float) and math.isfinite(x) for x in pose)
                    or not math.isclose(math.hypot(*pose[3:]), 1.0, abs_tol=1e-4)):
                raise ValueError(f"Invalid Track 1 Home {name!r} {key} (expected XYZ and unit xyzw)")


def _build_head_camera(raw: dict[str, Any] | None) -> HeadCameraConfig:
    defaults = HeadCameraConfig()
    if raw is None:
        return defaults
    raw_cx = raw.get("cx_new", defaults.cx_new)
    raw_cy = raw.get("cy_new", defaults.cy_new)
    return HeadCameraConfig(
        width=int(raw.get("width", defaults.width)),
        height=int(raw.get("height", defaults.height)),
        K=[[float(x) for x in row] for row in raw.get("K", defaults.K)],
        D=[float(x) for x in raw.get("D", defaults.D)],
        f_new=float(raw.get("f_new", defaults.f_new)),
        tilt_down_deg=float(raw.get("tilt_down_deg", defaults.tilt_down_deg)),
        out_width=int(raw.get("out_width", defaults.out_width)),
        out_height=int(raw.get("out_height", defaults.out_height)),
        cx_new=None if raw_cx is None else float(raw_cx),
        cy_new=None if raw_cy is None else float(raw_cy),
    )


def _build_wrist_camera(raw: dict[str, Any] | None) -> WristCameraConfig:
    defaults = WristCameraConfig()
    if raw is None:
        return defaults
    return WristCameraConfig(
        out_width=int(raw.get("out_width", defaults.out_width)),
        out_height=int(raw.get("out_height", defaults.out_height)),
        left_rotate_deg=int(raw.get("left_rotate_deg", defaults.left_rotate_deg)),
        right_rotate_deg=int(raw.get("right_rotate_deg", defaults.right_rotate_deg)),
    )


def _build_track1_wbc(raw: dict[str, Any] | None) -> Track1WbcConfig:
    defaults = Track1WbcConfig()
    if raw is None:
        return defaults
    raw_z_sdk = raw.get("z_table_sdk_m", defaults.z_table_sdk_m)
    if raw_z_sdk is not None and (
        isinstance(raw_z_sdk, bool) or not isinstance(raw_z_sdk, (int, float))
    ):
        raise ValueError(
            f"track1_wbc.z_table_sdk_m must be a number or null, got {raw_z_sdk!r}"
        )
    return Track1WbcConfig(
        ee_frames=[str(s) for s in raw.get("ee_frames", defaults.ee_frames)],
        reference_frames=[str(s) for s in raw.get("reference_frames", defaults.reference_frames)],
        require_wbc_poses_nonempty=bool(
            raw.get("require_wbc_poses_nonempty", defaults.require_wbc_poses_nonempty)
        ),
        leg_drift_fault_rad=float(raw.get("leg_drift_fault_rad", defaults.leg_drift_fault_rad)),
        head_drift_fault_rad=float(raw.get("head_drift_fault_rad", defaults.head_drift_fault_rad)),
        gripper_velocity_mps=float(raw.get("gripper_velocity_mps", defaults.gripper_velocity_mps)),
        gripper_effort=float(raw.get("gripper_effort", defaults.gripper_effort)),
        z_table_sdk_m=None if raw_z_sdk is None else float(raw_z_sdk),
        home_profiles=raw.get("home_profiles", defaults.home_profiles),
    )


def load_station_config(path: str | Path | None = None) -> StationConfig:
    """Load and validate a ``StationConfig`` from JSON (default: ``g1_station.json``)."""
    cfg_path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Station config JSON root must be an object, got {type(raw).__name__}")

    defaults = StationConfig()
    leg_profiles_raw = raw.get("leg_profiles", defaults.leg_profiles)
    home_profiles_raw = raw.get("home_profiles", defaults.home_profiles)
    guardrails = _default_guardrails()
    raw_guardrails = raw.get("guardrails")
    if isinstance(raw_guardrails, dict):
        for k, v in raw_guardrails.items():
            guardrails[str(k)] = float(v)
    elif raw_guardrails is not None:
        raise ValueError(f"guardrails must be an object, got {type(raw_guardrails).__name__}")

    cfg = StationConfig(
        hpu_url=str(raw.get("hpu_url", defaults.hpu_url)),
        track=str(raw.get("track", defaults.track)),
        readonly=bool(raw.get("readonly", defaults.readonly)),
        leg_profile=str(raw.get("leg_profile", defaults.leg_profile)),
        leg_profiles={str(k): [float(x) for x in v] for k, v in leg_profiles_raw.items()},
        head_q=[float(x) for x in raw.get("head_q", defaults.head_q)],
        z_table_g1=float(raw.get("z_table_g1", defaults.z_table_g1)),
        delta_t=[float(x) for x in raw.get("delta_t", defaults.delta_t)],
        t_tcp_to_grasp_offset=[
            float(x) for x in raw.get("t_tcp_to_grasp_offset", defaults.t_tcp_to_grasp_offset)
        ],
        home_profiles={str(k): [float(x) for x in v] for k, v in home_profiles_raw.items()},
        head_camera=_build_head_camera(raw.get("head_camera")),
        wrist_camera=_build_wrist_camera(raw.get("wrist_camera")),
        track1_wbc=_build_track1_wbc(raw.get("track1_wbc")),
        guardrails=guardrails,
    )
    _validate_station_config(cfg)
    return cfg


def save_station_config(cfg: StationConfig, path: str | Path | None = None) -> Path:
    """Validate and save a ``StationConfig`` to JSON, returning the written path."""
    _validate_station_config(cfg)
    out_path = (DEFAULT_CONFIG_PATH if path is None else Path(path)).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(cfg)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    return out_path
