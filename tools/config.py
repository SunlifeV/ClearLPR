from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigNode:
    """Attribute-accessible wrapper around nested YAML config dicts."""

    def __init__(self, data: dict[str, Any]):
        object.__setattr__(self, "_data", {})
        for key, value in data.items():
            self._data[key] = self._wrap(value)

    def _wrap(self, value: Any) -> Any:
        if isinstance(value, dict):
            return ConfigNode(value)
        if isinstance(value, list):
            return [self._wrap(item) for item in value]
        return value

    def __getattr__(self, name: str) -> Any:
        try:
            data = object.__getattribute__(self, "_data")
        except AttributeError as exc:
            raise AttributeError(name) from exc
        try:
            return data[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        data = object.__getattribute__(self, "_data")
        data[name] = self._wrap(value)

    def get(self, key: str, default: Any = None) -> Any:
        data = object.__getattribute__(self, "_data")
        return data.get(key, default)

    def __contains__(self, key: str) -> bool:
        data = object.__getattribute__(self, "_data")
        return key in data

    def __getstate__(self) -> dict[str, Any]:
        return self.to_dict()

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "_data", {})
        for key, value in state.items():
            self._data[key] = self._wrap(value)

    def to_dict(self) -> dict[str, Any]:
        output = {}
        for key, value in self._data.items():
            if isinstance(value, ConfigNode):
                output[key] = value.to_dict()
            elif isinstance(value, list):
                output[key] = [
                    item.to_dict() if isinstance(item, ConfigNode) else item for item in value
                ]
            else:
                output[key] = value
        return output


def load_config(path: str | Path) -> ConfigNode:
    """Load a YAML configuration file into a ConfigNode."""
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as file:
        config = ConfigNode(yaml.safe_load(file))
    config.runtime.config_path = str(path.resolve())
    return config
