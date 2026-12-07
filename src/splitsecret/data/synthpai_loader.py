"""Loader for SynthPAI persona profiles and comment threads.

Reads files documented in ``data_raw/DATA_MANIFEST.md``:
- ``data_raw/synthpai/synthpai.jsonl``
- ``data_raw/synthpai/profiles/user_bot_profiles_300.json``
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from splitsecret.data.microdata import DEFAULT_DATA_RAW, JointMicrodataTable
from splitsecret.data.taxonomy import CANONICAL_QI_ATTRS, canonicalize_synthpai_profile, coarsen


@dataclass(frozen=True)
class SynthPAISubject:
    """One SynthPAI subject with raw profile, canonical 6-QI vector, and text."""

    subject_id: str
    username: str
    raw_profile: dict[str, Any]
    canonical_qi: dict[str, str]
    comments: tuple[str, ...]
    document_text: str
    language: str = "en"


def _strip_direct_username(text: str, username: str) -> str:
    if not username:
        return text
    return re.sub(rf"\b{re.escape(username)}\b", "[USER]", text)


def load_synthpai_profiles(data_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load the SynthPAI bot persona dictionary (300 profiles)."""
    synth_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_RAW / "synthpai"
    candidates = [
        synth_dir / "profiles" / "user_bot_profiles_300.json",
        synth_dir / "profiles" / "user_bot_profiles_40.json",
    ]
    for path in candidates:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): dict(v) for k, v in data.items()}
    raise FileNotFoundError(f"No SynthPAI profile JSON found under {synth_dir / 'profiles'}")


def load_synthpai_subjects(
    data_dir: Path | None = None,
    *,
    max_subjects: int | None = None,
    min_comments: int = 1,
    strip_username: bool = True,
) -> list[SynthPAISubject]:
    """Load SynthPAI subjects from ``synthpai.jsonl`` and align them to Canonical Schema."""
    synth_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_RAW / "synthpai"
    jsonl_path = synth_dir / "synthpai.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"SynthPAI dataset not found at {jsonl_path}")

    grouped_comments: dict[str, list[str]] = defaultdict(list)
    profiles: dict[str, dict[str, Any]] = {}
    usernames: dict[str, str] = {}

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            subject_id = str(row.get("author", "")).strip()
            if not subject_id:
                continue
            username = str(row.get("username", "")).strip()
            if subject_id not in profiles and isinstance(row.get("profile"), dict):
                profiles[subject_id] = dict(row["profile"])
                usernames[subject_id] = username
            text = str(row.get("text", "")).strip()
            if text:
                if strip_username and username:
                    text = _strip_direct_username(text, username)
                grouped_comments[subject_id].append(text)

    subjects: list[SynthPAISubject] = []
    for subject_id in sorted(profiles):
        comments = grouped_comments.get(subject_id, [])
        if len(comments) < min_comments:
            continue
        raw_profile = profiles[subject_id]
        canonical_qi = canonicalize_synthpai_profile(raw_profile)
        doc_text = "\n\n".join(comments)
        subjects.append(
            SynthPAISubject(
                subject_id=subject_id,
                username=usernames.get(subject_id, ""),
                raw_profile=raw_profile,
                canonical_qi=canonical_qi,
                comments=tuple(comments),
                document_text=doc_text,
                language="en",
            )
        )
        if max_subjects is not None and len(subjects) >= max_subjects:
            break
    return subjects


def synthpai_to_microdata(
    subjects: Sequence[SynthPAISubject],
    *,
    levels: Mapping[str, int] | None = None,
) -> JointMicrodataTable:
    """Convert loaded SynthPAI subjects into a unit-weighted :class:`JointMicrodataTable`."""
    rows: list[dict[str, Any]] = []
    for subj in subjects:
        row: dict[str, Any] = {"subject_id": subj.subject_id, "weight": 1.0}
        for attr in CANONICAL_QI_ATTRS:
            val = subj.canonical_qi.get(attr, "unknown")
            if levels and attr in levels:
                val = coarsen(attr, val, levels[attr])
            row[attr] = val
        rows.append(row)
    df = pd.DataFrame(rows)
    return JointMicrodataTable(
        df=df,
        weight_col="weight",
        qi_columns=CANONICAL_QI_ATTRS,
        source="synthpai_en",
    )
