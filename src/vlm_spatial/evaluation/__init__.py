"""Offline CPU replay and portable tabular outputs."""

import csv
import json
from pathlib import Path

from .analysis import Tables, analyze
from .archive import load, read_json, recorded

__all__ = ["recorded", "reproduce"]


def write_tables(summary: Path, tables: Tables) -> None:
    """Write one CSV per table and a combined JSON file from the same rows."""
    summary.parent.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        path = summary.parent / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    summary.write_text(
        json.dumps(tables, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def reproduce(
    root: Path = Path("."),
    *,
    draws: int = 10_000,
    seed: int = 4542,
    figures: bool = True,
) -> Tables:
    """Rebuild all historical score tables and optionally the publication figures."""
    root = Path(root)
    items, index = load(root)
    training = read_json(root / "data/recorded/training.json")
    tables = analyze(items, index, training, draws=draws, seed=seed)
    for rows in tables.values():
        for row in rows:
            for field, value in row.items():
                if isinstance(value, float):
                    row[field] = round(value, 10) or 0.0
    write_tables(root / "results/summary.json", tables)
    if figures:
        from ..visualization import render

        render(root, tables, items, index)
    return tables
