"""External station adapter registry (keeps upstream Ora/ unmodified)."""

from __future__ import annotations

import importlib
from typing import Any

ADAPTERS: dict[str, str] = {
    "galbot_g1_sim": "g1_ora.adapters.galbot_g1_sim:make",
    "galbot_g1": "g1_ora.adapters.galbot_g1:make",
}


def load_adapter(name: str, args: Any):
    """Instantiate a registered station adapter by name."""
    if name not in ADAPTERS:
        available = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown station adapter {name!r} (available: {available})")
    target = ADAPTERS[name]
    module_name, _, attr = target.partition(":")
    if not module_name or not attr:
        raise ValueError(f"Invalid adapter target {target!r} for {name!r}")
    module = importlib.import_module(module_name)
    factory = getattr(module, attr)
    return factory(args)
