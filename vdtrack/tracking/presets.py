"""Resolve named tracker presets with single inheritance."""
from __future__ import annotations

from vdtrack.tracking.tracker import TrackerConfig


def resolve_preset(config: dict, name: str) -> TrackerConfig:
    presets = config["presets"]
    chain = []
    while name is not None:
        if name not in presets:
            raise KeyError(f"Unknown preset {name!r}; choose from {list(presets)}")
        if name in chain:
            raise ValueError(f"Preset inheritance loop at {name!r}")
        chain.append(name)
        name = presets[name].get("extends")
    values = dict(config["base"])
    for preset in reversed(chain):
        values.update({k: v for k, v in presets[preset].items() if k != "extends"})
    return TrackerConfig.from_dict(values)
