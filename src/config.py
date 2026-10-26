"""Experiment configuration: YAML files with `_base_` inheritance and CLI overrides."""
import copy
from pathlib import Path

import yaml


class Config(dict):
    """dict with attribute access (cfg.train.lr) that stays YAML-serializable."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key, value):
        self[key] = value

    @staticmethod
    def wrap(obj):
        if isinstance(obj, dict):
            return Config({k: Config.wrap(v) for k, v in obj.items()})
        if isinstance(obj, list):
            return [Config.wrap(v) for v in obj]
        return obj

    def to_dict(self):
        def unwrap(obj):
            if isinstance(obj, dict):
                return {k: unwrap(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [unwrap(v) for v in obj]
            return obj
        return unwrap(self)


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    base = data.pop("_base_", None)
    if base is not None:
        data = _merge(_load_yaml(path.parent / base), data)
    return data


def _apply_override(cfg: dict, item: str) -> None:
    """Apply one `a.b.c=value` override; the value is parsed as YAML (numbers, lists, null)."""
    key, _, raw = item.partition("=")
    if not raw:
        raise ValueError(f"override must look like key=value, got {item!r}")
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(raw)


def load_config(path: str, overrides: list[str] | None = None) -> Config:
    cfg = _load_yaml(Path(path))
    for item in overrides or []:
        _apply_override(cfg, item)
    return Config.wrap(cfg)


def save_config(cfg: Config, path: Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
