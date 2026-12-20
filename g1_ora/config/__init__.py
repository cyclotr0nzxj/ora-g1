"""Station configuration package for Galbot G1."""

from __future__ import annotations

from g1_ora.config.loader import (
    DEFAULT_CONFIG_PATH,
    HeadCameraConfig,
    StationConfig,
    Track1WbcConfig,
    WristCameraConfig,
    load_station_config,
    save_station_config,
)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "HeadCameraConfig",
    "StationConfig",
    "Track1WbcConfig",
    "WristCameraConfig",
    "load_station_config",
    "save_station_config",
]
