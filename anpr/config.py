"""Load config.toml. Paths in the config are relative to the project root.

A config.local.toml next to it (never overwritten by install.sh) overrides single keys, section by section:
the board keeps its own camera address, trigger and signal mode there.
"""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "config.toml"
    cfg = tomllib.loads(p.read_text(encoding="utf-8"))
    local = p.with_name("config.local.toml")
    if local.exists():
        _merge(cfg, tomllib.loads(local.read_text(encoding="utf-8")))
    for section, key in (("data", "allowed_csv"), ("data", "db"), ("data", "photos_dir")):
        cfg[section][key] = str((ROOT / cfg[section][key]).resolve())
    return cfg
