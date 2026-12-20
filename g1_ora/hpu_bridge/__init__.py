"""Lightweight Python 3.8 HPU Bridge package for Galbot G1."""

from __future__ import annotations

from typing import Any

_EXPORTS = {
    "BridgeSafetyConfig": ("g1_ora.hpu_bridge.bridge_server", "BridgeSafetyConfig"),
    "DEFAULT_PORT": ("g1_ora.hpu_bridge.protocol", "DEFAULT_PORT"),
    "GalbotSdkBackend": ("g1_ora.hpu_bridge.backend", "GalbotSdkBackend"),
    "HpuBridgeClient": ("g1_ora.hpu_bridge.protocol", "HpuBridgeClient"),
    "HpuBridgeServer": ("g1_ora.hpu_bridge.bridge_server", "HpuBridgeServer"),
    "MAX_FRAME_BYTES": ("g1_ora.hpu_bridge.protocol", "MAX_FRAME_BYTES"),
    "MockG1Backend": ("g1_ora.hpu_bridge.backend", "MockG1Backend"),
    "ProtocolError": ("g1_ora.hpu_bridge.protocol", "ProtocolError"),
    "RobotHardwareBackend": ("g1_ora.hpu_bridge.backend", "RobotHardwareBackend"),
    "RunningBridge": ("g1_ora.hpu_bridge.bridge_server", "RunningBridge"),
    "parse_hpu_url": ("g1_ora.hpu_bridge.protocol", "parse_hpu_url"),
    "read_frame": ("g1_ora.hpu_bridge.protocol", "read_frame"),
    "start_bridge_in_thread": ("g1_ora.hpu_bridge.bridge_server", "start_bridge_in_thread"),
    "write_frame": ("g1_ora.hpu_bridge.protocol", "write_frame"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    mod_name, attr_name = target
    mod = __import__(mod_name, fromlist=[attr_name])
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val

