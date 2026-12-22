"""Prepare pinned private assets. CPU-only replay never needs these files."""

import json
from pathlib import Path
from zipfile import ZipFile

from .io import Record, exclusive, pins, rows, verify, verify_model, write
from .spinbench import export_splits, fetch


def prepare(
    root: Path = Path(".local"),
    source: Path | None = None,
    training: bool = False,
    data_only: bool = False,
) -> Record:
    if source is not None and root.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a destination outside the source directory")
    specs = pins()
    data = root / "data"
    if training and data_only:
        raise ValueError("Use --training without --data-only to build synthetic views")
    with exclusive(root):
        fetch(
            specs["dataset"],
            data / "raw",
            source / "data/raw" if source else None,
            True,
        )
        if not data_only:
            fetch(
                specs["model"],
                root / "model",
                source / "models/Qwen3.5-2B" if source else None,
                False,
            )
            verify_model(root / "model")
        records = rows(data / "raw/test.jsonl")
        with ZipFile(data / "raw/images.zip") as archive:
            summary: Record = {
                "revision": specs["dataset"]["revision"],
                "model_revision": None if data_only else specs["model"]["revision"],
                "splits": export_splits(data, archive, records),
            }
            if training:
                from .synthetic import build

                summary["synthetic"] = build(root, archive, records, source)
            elif (data / "manifest.json").exists():
                existing = json.loads((data / "manifest.json").read_bytes())
                if "synthetic" in existing:
                    verify(
                        data / "train/checksums.json",
                        existing["synthetic"]["checksums"],
                    )
                    summary["synthetic"] = existing["synthetic"]
        write(data / "manifest.json", summary)
        return summary
