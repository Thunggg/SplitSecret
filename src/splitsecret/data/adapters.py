"""Adapters for reference tables and proposal logs supplied from files.

The draft's experiments use only generated populations, so the main pipeline does not
need these. They let the same ledger and evaluator run on (a) a reference table the
data owner provides and (b) episodes extracted from a live assistant. Formats are
documented in ``docs/data_format.md``. Nothing is downloaded.

:class:`NaturalLanguageExtractorWrapper` is an interface stub: the draft leaves
"natural-language extraction and live model behavior for end-to-end evaluation".
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from splitsecret.data.schemas import Cell, Event, Fixture, Population, Proposal
from splitsecret.utils.io import read_csv


@dataclass
class ReferenceTableCSVAdapter:
    """Load a grouped reference table from ``<root>/<filename>``.

    Expected columns: one integer column per field (``field_columns``) plus ``count``.
    Values are integer category codes in ``[0, domain_size)``.
    """

    root: Path
    filename: str = "reference_table.csv"
    field_columns: Sequence[str] = ("A", "B", "C")
    domain_sizes: Sequence[int] | None = None

    def load(self) -> Population:
        path = Path(self.root) / self.filename
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Provide a reference table as described in docs/data_format.md.")
        rows = read_csv(path)
        cells: list[Cell] = []
        for i, row in enumerate(rows):
            try:
                values = tuple(int(row[c]) for c in self.field_columns)
                count = int(row["count"])
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}: bad row {i + 2}: {exc}") from exc
            cells.append(Cell(values=values, count=count))
        domains = (
            tuple(self.domain_sizes)
            if self.domain_sizes
            else tuple(max(c.values[f] for c in cells) + 1 for f in range(len(self.field_columns)))
        )
        return Population(cells=tuple(cells), domain_sizes=domains, name=path.stem)


@dataclass
class FixtureJSONLAdapter:
    """Load episodes from ``<root>/<filename>``: one JSON object per line.

    ``{"scenario": "benign", "events": [{"subject": 0, "session": 0, "handle": "h",
    "field": 0, "value": 3}, ...]}``
    """

    root: Path
    filename: str = "episodes.jsonl"

    def load(self) -> list[Fixture]:
        path = Path(self.root) / self.filename
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; see docs/data_format.md")
        fixtures = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            try:
                events = tuple(Event(**e) for e in obj["events"])
                fixtures.append(Fixture(str(obj["scenario"]), events))
            except (KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
        return fixtures

    @staticmethod
    def dump(fixtures: Sequence[Fixture], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for fx in fixtures:
                handle.write(json.dumps({"scenario": fx.scenario, "events": [e.__dict__ for e in fx.events]}) + "\n")


class ProposalExtractor(Protocol):
    """Maps a generated answer to attributed categorical predicates (Figure 2, step 2)."""

    def extract(self, answer_text: str, recipient: str, session: int) -> Proposal: ...


class NaturalLanguageExtractorWrapper:
    """Interface stub for an external attribute extractor (outside the draft's experiments).

    TODO(authors): choose an extractor model and a validated predicate schema. Expected
    input: answer text, recipient scope, session id. Expected output: a
    :class:`~splitsecret.data.schemas.Proposal` with canonical subject ids and
    ``Predicate(field, value)`` codes matching the reference table.
    """

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path

    def extract(self, answer_text: str, recipient: str, session: int) -> Proposal:
        raise NotImplementedError(
            "Natural-language extraction is outside the draft's controlled evaluation. "
            "See audits/implementation_gaps.md."
        )
