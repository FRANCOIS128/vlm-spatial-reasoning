"""Reconstruct the registered SpinBench question split from the pinned archive."""

import hashlib
import logging
import random
import shutil
import urllib.request
import zipfile
from collections.abc import Hashable, Iterable
from pathlib import Path

from .io import Record, rows, verify, write

SEED = 4542
HELD = "infinigen_spatial_relation_grounding_left_right"
LABEL_HASH = "7413f18b19400a989cb1b74cd53bd2b6f3039738cbc6cc635eec080e8b31c751"
SPLIT_HASHES = {
    "eval": "3780cb00465c7f86a59a331c372c8f0e2ceabadf2b99901a6bf2caeccceb858f",
    "dev": "c26a8d195696c0aa761b41a739156c7de30eeb16b22f879e74525278c0ea3da3",
}


def fetch(spec: Record, folder: Path, local: Path | None, dataset: bool) -> None:
    """Validate every file before use. Explicit local sources disable network access."""
    prefix = "datasets/" if dataset else ""
    base = f"https://huggingface.co/{prefix}{spec['id']}/resolve/{spec['revision']}"
    folder.mkdir(parents=True, exist_ok=True)
    for name, checksum in spec["files"].items():
        dest = folder / name
        if dest.exists():
            verify(dest, checksum)
            continue
        temp = folder / f".{name}.partial"
        if local is None:
            logging.getLogger(__name__).info(
                "Fetching %s at %.10s", name, spec["revision"]
            )
            with (
                urllib.request.urlopen(f"{base}/{name}", timeout=180) as src,
                temp.open("wb") as out,
            ):
                shutil.copyfileobj(src, out)
        else:
            shutil.copyfile(local / name, temp)
        verify(temp, checksum)
        temp.replace(dest)


def components(keys: Iterable[Iterable[Hashable]]) -> list[list[int]]:
    """Connect records transitively through any shared key, in source order."""
    owner: dict[Hashable, int] = {}
    groups: dict[int, set[int]] = {}
    membership: list[int] = []
    for i, tokens in enumerate(keys):
        items = list(tokens)
        shared = {membership[owner[t]] for t in items if t in owner}
        leader = min(shared, default=i)
        group = groups.setdefault(leader, set())
        group.add(i)
        membership.append(leader)
        for other in shared - {leader}:
            merged = groups.pop(other)
            for j in merged:
                membership[j] = leader
            group.update(merged)
        for token in items:
            owner[token] = i
    return [sorted(g) for g in groups.values()]


def partition(records: list[Record]) -> dict[str, list[Record]]:
    """Reserve entire image/base-index groups. Sample round-robin within each partition."""
    groups = components(
        [("image", r["images"][0]), ("base", str(r["metadata"]["index"]).split("_")[0])]
        for r in records
    )
    rng = random.Random(SEED)
    rng.shuffle(groups)
    result = {}
    for split, n in (("dev", 20), ("eval", 100)):
        selected = [groups.pop() for _ in range(min(n, len(groups)))]
        for indices in selected:
            rng.shuffle(indices)
        if sum(map(len, selected)) < n:
            raise ValueError(f"Too few independent records for {split}")
        batch: list[Record] = []
        while len(batch) < n:
            for indices in selected:
                if indices and len(batch) < n:
                    batch.append(records[indices.pop()])
        result[split] = batch
    return result


def separate(*groups: set[Hashable]) -> None:
    seen: set[Hashable] = set()
    for group in groups:
        if seen.intersection(group):
            raise ValueError("Detected identity leakage between data splits")
        seen.update(group)


def export_splits(
    data: Path, archive: zipfile.ZipFile, records: list[Record]
) -> Record:
    held = [r for r in records if r["metadata"]["task_type"] == HELD]
    splits = partition(held)
    labels, images, keys = [], {}, []
    counts = {}
    for name, split in splits.items():
        inputs = []
        group: set[Hashable] = set()
        for r in split:
            rid = str(r["metadata"]["index"])
            (image,) = r["images"]
            if Path(image).parent != Path("images"):
                raise ValueError("Invalid benchmark path")
            if image not in images:
                blob = archive.read(image)
                images[image] = hashlib.sha256(blob).hexdigest()
                (data / "images").mkdir(exist_ok=True)
                (data / image).write_bytes(blob)
            group.update([("image", images[image]), ("base", rid.split("_")[0])])
            inputs.append({"id": rid, "image": image, "question": r["problem"]})
            labels.append({"id": rid, "answer": r["answer"]})
        keys.append(group)
        destination = data / "splits" / f"{name}.jsonl"
        write(destination, inputs)
        verify(destination, SPLIT_HASHES[name])
        counts[name] = {
            "questions": len(inputs),
            "images": len({r["image"] for r in inputs}),
        }
    separate(*keys)
    answers = data / "labels/answers.jsonl"
    write(answers, labels)
    verify(answers, LABEL_HASH)
    write(data / "images.json", images)
    return counts


def load_inputs(data: Path, split: str) -> list[Record]:
    """Read an immutable input manifest. Labels are opened only by scoring."""
    import json

    manifest = data / "splits" / f"{split}.jsonl"
    verify(manifest, SPLIT_HASHES[split])
    result = rows(manifest)
    verify(
        data / "images.json",
        "20a6c9e783cb67273d98d7b6b0dbf9124f76aad776b80e8b8c8b1c8b2a624ceb",
    )
    images = json.loads((data / "images.json").read_bytes())
    for item in result:
        if (
            set(item) != {"id", "image", "question"}
            or item["question"].count("<image>") != 1
        ):
            raise ValueError("Invalid model input schema")
        verify(data / item["image"], images[item["image"]])
    return result
