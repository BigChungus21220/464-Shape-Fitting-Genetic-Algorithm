"""Helper class which allows us to load a config file to the global context instead of passing settings between functions."""

from typing import Any
from pathlib import Path
import yaml


class ConfigNode(dict[Any, Any]):
    def __init__(
        self,
        data: dict[Any, Any] | None = None,
        _path: tuple[str, ...] = (),
        _root: "ConfigNode | None" = None,
    ):
        super().__init__()
        object.__setattr__(self, "_path", _path)
        object.__setattr__(self, "_root", self if _root is None else _root)
        for k, v in (data or {}).items():
            self[k] = self._wrap(v, _path + (str(k),))

    def _wrap(self, v: Any, path: tuple[str, ...]):
        if isinstance(v, dict):
            return ConfigNode(v, _path=path, _root=self._root)
        if isinstance(v, list):
            return [self._wrap(item, path + (f"[{i}]",)) for i, item in enumerate(v)]
        return v

    def _format_path(self, path: tuple[str, ...]) -> str:
        out = ""
        for part in path:
            if part.startswith("["):
                out += part
            else:
                out = f"{out}.{part}" if out else part
        return out

    def _find_best_match(self, key: str, target_path: tuple[str, ...]) -> str | None:
        matches: list[tuple[str, ...]] = []

        def walk(node: ConfigNode):
            if isinstance(node, ConfigNode):
                for k, v in node.items():
                    child_path = node._path + (str(k),)
                    if k == key:
                        matches.append(child_path)
                    walk(v)
            elif isinstance(node, list):
                for item in node:
                    walk(item)

        walk(self._root)
        if not matches:
            return None

        def score(candidate: tuple[str, ...]) -> tuple[int, int, str]:
            common = 0
            for a, b in zip(target_path, candidate):
                if a == b:
                    common += 1
                else:
                    break
            # Maximize common prefix segments, then prefer shallower paths
            return (common, -len(candidate), self._format_path(candidate))

        best = max(matches, key=score)
        return self._format_path(best)

    def _missing_message(self, key: str) -> str:
        full_tuple = self._path + (key,)
        full_path = self._format_path(full_tuple)
        suggestion = self._find_best_match(key, full_tuple)
        if suggestion:
            return f"Config key missing: '{full_path}'.  Did you mean: '{suggestion}'?"
        return f"Config key missing: '{full_path}'"

    def __getattr__(self, key: str):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(self._missing_message(key)) from e

    def __setattr__(self, key: str, value: Any):
        self[key] = self._wrap(value, self._path + (key,))


class Config(ConfigNode):
    def load(self, path: str | Path) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        self.clear()
        for k, v in data.items():
            self[k] = self._wrap(v, (str(k),))


cfg = Config()