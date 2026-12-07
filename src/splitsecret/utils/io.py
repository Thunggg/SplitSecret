"""File helpers, including number formatting identical to the draft's evaluator."""

from __future__ import annotations

import csv
import json
import math
import os
import threading
from collections.abc import Iterable, Sequence
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any


def js_to_fixed(value: float, digits: int = 3) -> str:
    """Format like JavaScript ``Number.prototype.toFixed``.

    ``toFixed`` rounds the exact binary value half away from zero, which differs from
    Python's ``format`` on exact ties (for example 0.0625 -> "0.063" in JS). The draft's
    CSVs were written with ``toFixed(3)``, so the exporters use this function.
    """
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    quantum = Decimal(1).scaleb(-digits)
    rounded = Decimal(value).quantize(quantum, rounding=ROUND_HALF_UP)
    text = format(rounded, "f")
    if text.startswith("-") and Decimal(text) == 0:
        text = text[1:]
    return text


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    """Write a comma-separated file with ``\\n`` line endings and a trailing newline.

    Matches the scaffold's ``csv`` helper (no quoting; values never contain commas).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [",".join(str(v) for v in header)]
    for row in rows:
        lines.append(",".join("" if v is None else str(v) for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n"
    tmp_path = path.parent / f".{path.name}.{threading.get_ident()}.tmp"
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, sort_keys=True) + "\n")
