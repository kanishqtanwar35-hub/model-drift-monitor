"""Load config/config.yaml, with defaults that match it.

Deliberately plain dicts rather than a settings object from a dependency. The
config here is a dozen numbers; a schema library would be more code than the
thing it validates, and the failure mode that actually matters - a threshold
that is wrong for your data - is not one a schema can catch.

`config/config.yaml` documents the cost of every number it contains. That is
the part worth reading; this file is just the loader.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

DEFAULTS: Dict[str, Any] = {
    "reference": {"bins": 10, "sample_size": 5000},
    "detection": {"alpha": 0.05, "min_rows": 100, "new_category_mass": 0.005},
    "thresholds": {
        "psi": {"low": 0.10, "medium": 0.20, "high": 0.30},
        "jensen_shannon": {"low": 0.10, "medium": 0.20, "high": 0.30},
    },
    "calibration": {
        "percentiles": {"low": 95.0, "medium": 99.0, "high": 99.9},
        "iterations": 200,
        "practical_floor": {
            "psi": {"low": 0.05, "medium": 0.12, "high": 0.25},
            "jensen_shannon": {"low": 0.05, "medium": 0.10, "high": 0.20},
        },
    },
}

DEFAULT_PATH = Path("config/config.yaml")


def _merge(base: dict, override: dict) -> dict:
    """Recursive merge, so a config that sets one threshold does not silently
    delete the other five."""
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load(path: Optional[Any] = None) -> Dict[str, Any]:
    """Config from disk merged over the defaults.

    A missing file is not an error: the defaults are usable, and refusing to
    run a scheduled monitor because a config file moved is a worse failure than
    running it with documented defaults.
    """
    import yaml

    path = Path(path or DEFAULT_PATH)
    if not path.exists():
        return dict(DEFAULTS)
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return _merge(DEFAULTS, loaded)
