"""Station adapter registry and Galbot G1 simulation/hardware adapters."""

from __future__ import annotations

from g1_ora.adapters.galbot_g1 import (
    GalbotG1RealStation,
    pose_to_mount_xyzw,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
    slerp_xyzw,
)
from g1_ora.adapters.galbot_g1_sim import GalbotG1SimStation, Job, make
from g1_ora.adapters.registry import ADAPTERS, load_adapter

__all__ = [
    "ADAPTERS",
    "GalbotG1RealStation",
    "GalbotG1SimStation",
    "Job",
    "load_adapter",
    "make",
    "pose_to_mount_xyzw",
    "quat_xyzw_to_rotmat",
    "rotmat_to_quat_xyzw",
    "slerp_xyzw",
]
