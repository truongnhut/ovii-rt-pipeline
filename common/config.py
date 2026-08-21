"""Load + memoise the pipeline configuration.

The config file lives at `pipeline/config.yaml` by default. Override with
the `OVII_PIPELINE_CONFIG` environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

_DEFAULT = Path(__file__).resolve().parent.parent / "config.yaml"
_CACHE: Optional[Dict[str, Any]] = None


def load(path: Optional[Any] = None) -> Dict[str, Any]:
    """Return the parsed pipeline config (memoised)."""
    global _CACHE
    if _CACHE is not None and path is None:
        return _CACHE
    target = Path(path) if path else Path(os.environ.get("OVII_PIPELINE_CONFIG", _DEFAULT))
    with target.open() as f:
        cfg = yaml.safe_load(f)
    if path is None:
        _CACHE = cfg
    return cfg


def cache_dir(*subkeys: str) -> Path:
    """Return an absolute Path under the configured cache root.

    `cache_dir("cutout_subdir")` → `<cache.root>/<cache.cutout_subdir>/`.
    Creates parents on demand.
    """
    cfg = load()
    root = Path(cfg["cache"]["root"])
    if not root.is_absolute():
        root = Path(__file__).resolve().parent.parent.parent / root
    out = root
    for k in subkeys:
        out = out / cfg["cache"][k]
    out.mkdir(parents=True, exist_ok=True)
    return out
