"""Small shared helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_json(path: Any, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit LF so a file written on Windows is byte-identical to one written
    # on Linux; these get committed, and a diff caused by line endings buries
    # the diff that matters.
    path.write_text(json.dumps(data, indent=2, default=str),
                    encoding="utf-8", newline="\n")


def load_json(path: Any) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
