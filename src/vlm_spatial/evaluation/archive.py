"""Validate the portable trial archive before exposing answers or scores."""

import csv
import json
import math
import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

from ..data.io import digest
from ..grounding import rectangles
from ..inference.questions import flip, names

MAIN = (
    "direct",
    "thinking",
    "target",
    "expanded",
    "pair",
    "area_matched",
    "target_shift",
    "expanded_shift",
    "pair_shift",
)
VIEWS = ("direct", "duplicate", "pair")
MODELS = ("frozen", "fixed", "shuffled", "fixed_lr1e-4", "shuffled_lr1e-4")
SEEDS = (4542, 5542, 6542)
KINDS = ("relation", "object_choice")
Row = dict[str, Any]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True, slots=True)
class Trial:
    run: str
    view: str
    swapped: bool
    id: str
    seed: int
    prediction: str | None
    call_s: float
    tokens: int
    memory_gb: float

    @classmethod
    def parse(cls, row: dict[str, str]) -> "Trial":
        if row["swapped"] not in {"0", "1"} or row["final"] not in {"A", "B", ""}:
            raise ValueError("Malformed option or order")
        if row["finish"] != ("stop" if row["final"] else "length") or (
            not row["final"] and row["view"] != "thinking"
        ):
            raise ValueError("Unexpected termination in recorded run")
        trial = cls(
            row["run"],
            row["view"],
            row["swapped"] == "1",
            row["id"],
            int(row["seed"]),
            row["final"] or None,
            float(row["call_s"]),
            int(row["tokens"]),
            float(row["memory_gb"]),
        )
        if not all(
            math.isfinite(x) and x > 0
            for x in (trial.call_s, trial.tokens, trial.memory_gb)
        ):
            raise ValueError("Invalid timing, memory or token count")
        return trial

    @property
    def key(self) -> tuple[str, str, bool, str, int]:
        return self.run, self.view, self.swapped, self.id, self.seed

    @property
    def content(self) -> str | None:
        """Represent content in original option space, including for object choices."""
        if self.swapped and self.prediction:
            return flip(self.prediction)
        return self.prediction


TrialIndex = dict[tuple[str, str, bool, str, int], Trial]


def load_trials(path: Path, ids: list[str]) -> TrialIndex:
    expected = set(product(["main"], MAIN, [False], ids, SEEDS))
    expected.update(product(MODELS, VIEWS, [False, True], ids, SEEDS))
    index: TrialIndex = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            trial = Trial.parse(row)
            if trial.key in index:
                raise ValueError(f"Duplicate trial {trial.key}")
            index[trial.key] = trial
    if index.keys() != expected:
        raise ValueError("Missing or unexpected trial in the historical grid")
    return index


def verify(directory: Path) -> None:
    checks = read_json(directory / "sha256.json")
    mandatory = {
        "mapping.json",
        "labels.json",
        "predictions.csv",
        "provenance.json",
        "training.json",
    }
    images = {f"images/i{i:03}.png" for i in range(1, 55)}
    if checks.keys() != mandatory | images:
        raise ValueError("Unexpected archive manifest")
    for name, checksum in checks.items():
        if digest(directory / name) != checksum:
            raise ValueError(f"SHA-256 mismatch for {name}")


def _validate_geometry(item: Row) -> None:
    width, height = item["size"]
    if (
        width <= 0
        or height <= 0
        or set(item["crops"]) != set(MAIN[2:])
        or set(item["boxes"]) != {"target", "reference"}
    ):
        raise ValueError("Incomplete localization record")
    if names(item["question"]) != (item["target"], item["reference"]):
        raise ValueError("Object names changed")
    windows = rectangles(item["boxes"], (width, height))
    for view, rect in item["crops"].items():
        if tuple(rect) != windows[view]:
            raise ValueError(f"Changed crop geometry for {item['id']}, {view}")


def load(root: Path) -> tuple[list[Row], TrialIndex]:
    folder = root / "data/recorded"
    verify(folder)
    items = read_json(folder / "mapping.json")
    ids = [q["id"] for q in items]
    if ids != [f"q{i:03}" for i in range(1, 101)] or len(
        {q["source_id"] for q in items}
    ) != len(items):
        raise ValueError("Missing, reordered or duplicate question")
    if {q["image_id"] for q in items} != {f"i{i:03}" for i in range(1, 55)}:
        raise ValueError("Unexpected image set")
    for q in items:
        if (
            q["image_path"] != f"data/recorded/images/{q['image_id']}.png"
            or q["type"] not in KINDS
            or not re.fullmatch(r"\d+_\d+", q["source_id"])
        ):
            raise ValueError("Unexpected image path, type or question identifier")
        _validate_geometry(q)
    trials = load_trials(folder / "predictions.csv", ids)
    labels = read_json(folder / "labels.json")
    if set(labels) != set(ids) or set(labels.values()) != {"A", "B"}:
        raise ValueError("Missing or invalid evaluation labels")
    for q in items:
        q["answer"] = labels[q["id"]]
    return items, trials


def recorded(root: Path = Path(".")) -> list[Row]:
    """Return follow-up answers for the viewer, with timings from those sessions."""
    items, index = load(root)
    for q in items:
        q["crops"]["duplicate"] = [0, 0, *q["size"]]
        q["trials"] = [
            {
                "model": t.run,
                "view": t.view,
                "swapped": t.swapped,
                "seed": t.seed,
                "prediction": t.prediction,
                "call_s": t.call_s,
            }
            for model, view, swap, seed in product(MODELS, VIEWS, (False, True), SEEDS)
            for t in [index[model, view, swap, q["id"], seed]]
        ]
    return items
