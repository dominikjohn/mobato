"""Configuration objects describing a mobato run.

    from mobato.config import RunConfig, load_config, save_config

    cfg = load_config("scan.yaml")
    cfg = cfg.replace(retrieval=cfg.retrieval.replace(window=5))
    save_config(cfg, "scan_w5.yaml")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mobato.config.base import ConfigBase, ConfigError
from mobato.config.regions import BackgroundAreas, Region
from mobato.config.run import (
    BinConfig,
    ExecutionConfig,
    GeometryConfig,
    OutputConfig,
    PaganinConfig,
    PostConfig,
    PrepConfig,
    ReconConfig,
    RetrievalConfig,
    RunConfig,
    ScanConfig,
    StitchConfig,
)

__all__ = [
    "BinConfig",
    "BackgroundAreas",
    "ConfigBase",
    "ConfigError",
    "ExecutionConfig",
    "GeometryConfig",
    "OutputConfig",
    "PaganinConfig",
    "PostConfig",
    "PrepConfig",
    "ReconConfig",
    "Region",
    "RetrievalConfig",
    "RunConfig",
    "ScanConfig",
    "StitchConfig",
    "load_config",
    "loads_config",
    "save_config",
    "dumps_config",
]


def _read_yaml(text: str) -> Any:
    import yaml
    return yaml.safe_load(text)


def _write_yaml(data: Any) -> str:
    import yaml
    return yaml.safe_dump(data, sort_keys=False, default_flow_style=False)


def loads_config(text: str, fmt: str = "yaml") -> RunConfig:
    """Parse a run config from a YAML or JSON string."""
    data = json.loads(text) if fmt == "json" else _read_yaml(text)
    if data is None:
        raise ConfigError("configuration is empty")
    return RunConfig.from_dict(data)


def dumps_config(config: RunConfig, fmt: str = "yaml") -> str:
    """Serialise a run config to a YAML or JSON string."""
    data = config.to_dict()
    return json.dumps(data, indent=2) if fmt == "json" else _write_yaml(data)


def load_config(path: str | Path) -> RunConfig:
    """Load a run config from a .yaml/.yml/.json file."""
    path = Path(path)
    fmt = "json" if path.suffix.lower() == ".json" else "yaml"
    try:
        text = path.read_text()
    except OSError as exc:
        raise ConfigError(f"could not read {path}: {exc}") from exc
    try:
        return loads_config(text, fmt=fmt)
    except ConfigError as exc:
        # Name the file in the error.
        raise ConfigError(f"{path}: {exc}") from exc


def save_config(config: RunConfig, path: str | Path) -> Path:
    """Write a run config to a .yaml/.yml/.json file. Returns the path."""
    path = Path(path)
    fmt = "json" if path.suffix.lower() == ".json" else "yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_config(config, fmt=fmt))
    return path
