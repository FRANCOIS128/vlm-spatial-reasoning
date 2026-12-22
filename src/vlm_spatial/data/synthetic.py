"""Build synthetic questions from other tasks, then partition before augmentation."""

import hashlib
import io
import logging
import random
from collections.abc import Hashable, Iterator, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageOps

from ..grounding import pixel_boxes, rectangles, render
from ..inference import MLXModel, engine, relation_question, swap_options
from ..inference.questions import SUFFIX, flip, messages
from .io import Record, cache, digest, fingerprint, pins, rows, verify, write
from .spinbench import HELD, SEED, components, separate

SOURCE_TASKS = {
    "infinigen_spatial_relation_grounding_far_near",
    "infinigen_spatial_relationship_front_behind",
}
HISTORICAL_PROMPT = "7809d4b4ac410a570c6ecdc900ed56b2ea61eeb92a1c2726251fdd31174f2f2e"
HISTORICAL_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
HISTORICAL_LOCALIZATION = (
    "8a69386b1696c377846b3114ad1bf09cf6c4d010654242a82671c6ef7ac9e08a"
)


@dataclass(frozen=True)
class Pair:
    image: str
    sha: str
    a: str
    b: str
    center_a: tuple[float, ...]
    center_b: tuple[float, ...]

    @property
    def identities(self) -> set[Hashable]:
        # Either named centre is enough to exclude the entire pair, including
        # exact layouts with the A/B roles exchanged.
        return {self.sha, (self.a, self.center_a), (self.b, self.center_b)}

    @property
    def a_left(self) -> bool:
        return self.center_a[0] < self.center_b[0]


def candidates(archive: ZipFile, records: list[Record]) -> list[Pair]:
    def read(r: Record) -> Pair:
        m = r["metadata"]
        (name,) = r["images"]
        return Pair(
            name,
            hashlib.sha256(archive.read(name)).hexdigest(),
            m["objectA"],
            m["objectB"],
            tuple(m["centerA"]),
            tuple(m["centerB"]),
        )

    held = set()
    for row in records:
        if row["metadata"]["task_type"] == HELD:
            held.update(read(row).identities)
    unique: dict[tuple[str, frozenset[str]], Pair] = {}
    for row in records:
        if row["metadata"]["task_type"] not in SOURCE_TASKS:
            continue
        pair = read(row)
        if pair.identities & held or abs(pair.center_a[0] - pair.center_b[0]) < 53:
            continue
        unique.setdefault((pair.sha, frozenset((pair.a, pair.b))), pair)
    result = sorted(unique.values(), key=lambda p: (p.image, p.a, p.b))
    separate(held, {k for pair in result for k in pair.identities})
    return result


def validation_indices(pairs: list[Pair]) -> set[int]:
    groups = components(p.identities for p in pairs)
    random.Random(SEED).shuffle(groups)
    selected: set[int] = set()
    for indices in groups:
        if len(selected) >= round(len(pairs) * 0.15):
            break
        selected.update(indices)
    if not 0 < len(selected) < len(pairs):
        raise ValueError("Cannot form a disjoint validation set")
    ids = [
        {k for i, p in enumerate(pairs) if (i in selected) == val for k in p.identities}
        for val in (True, False)
    ]
    separate(*ids)
    return selected


def questions(pair: Pair, mirrored: bool) -> Iterator[tuple[str, str, str]]:
    a, b = pair.a.replace("_", " "), pair.b.replace("_", " ")
    correct = "A" if pair.a_left != mirrored else "B"
    yield "relation_ab", relation_question(a, b), correct
    yield "relation_ba", relation_question(b, a), flip(correct)
    for side, letter in (("left", correct), ("right", flip(correct))):
        question = (
            f"From the viewer's perspective, which object is on the {side} in the image?"
            f"\nA. {a}\nB. {b}\n{SUFFIX}"
        )
        yield f"which_{side}", question, letter


def mirror_box(box: Sequence[float], width: int) -> list[float]:
    x, y, u, v = box
    return [width - u, y, width - x, v]


def _recorded(directory: Path, source: Path | None, revision: str) -> list[Record]:
    """Keep the immutable archived raw generations independent of local MLX versions."""
    original = source / "data/train/localization.jsonl" if source else None
    archive = directory / "recorded.jsonl"
    compatible = (
        revision == HISTORICAL_REVISION
        and hashlib.sha256(engine.LOCATE.encode()).hexdigest() == HISTORICAL_PROMPT
    )
    if original is not None and original.is_file():
        if not compatible:
            raise ValueError(
                "Historical localizations require the original model and prompt"
            )
        verify(original, HISTORICAL_LOCALIZATION)
        if not archive.exists():
            write(archive, rows(original))
    if not compatible or not archive.exists():
        return []
    verify(archive, HISTORICAL_LOCALIZATION)
    return rows(archive)


def _locations(
    root: Path, pairs: list[Pair], archive: ZipFile, source: Path | None
) -> list[Record]:
    directory = root / "data/train/locations"
    spec = pins()["model"]
    history = _recorded(directory, source, spec["revision"])
    if history and len(history) != len(pairs):
        raise ValueError("Incompatible historical localizations")
    if not history:
        protocol = {
            "model": spec,
            "prompt": engine.LOCATE,
            "engine_sha256": digest(Path(engine.__file__)),
            "runtime": {
                name: version(name)
                for name in ("mlx", "mlx-vlm", "transformers", "Pillow")
            },
        }
        directory = directory / fingerprint(protocol)
        write(directory / "protocol.json", protocol)
    model = None
    locations: list[Record] = []
    for i, p in enumerate(pairs):
        key = fingerprint(
            {"pair": [p.sha, p.a, p.b, SEED + i], "protocol": directory.name}
        )
        path = directory / f"{i}.json"
        with Image.open(io.BytesIO(archive.read(p.image))) as image:
            if history:
                old = history[i]
                if (old["image"], old["a"], old["b"]) != (p.image, p.a, p.b):
                    raise ValueError("Mismatched historical training pair")
                prediction = pixel_boxes(old["raw_output"], image.size)
                if prediction != old["boxes_pixels"]:
                    raise ValueError("Incorrect cached pixel coordinates")
            elif path.exists():
                prediction = cache(path, key)
            else:
                model = model or MLXModel(root / "model")
                prediction = model.locate(
                    image.convert("RGB"),
                    p.a.replace("_", " "),
                    p.b.replace("_", " "),
                    SEED + i,
                )
                cache(path, key, prediction)
                logging.getLogger(__name__).info(
                    "Localized training pair %d/%d", i + 1, len(pairs)
                )
            locations.append(prediction)
    return locations


def _views(
    out: Path, i: int, source: Image.Image, loc: Record, mirrored: bool
) -> dict[str, list[str]]:
    image = ImageOps.mirror(source) if mirrored else source
    boxes = {
        key: mirror_box(loc[key], image.width) if mirrored else loc[key]
        for key in ("target", "reference")
    }
    frames = rectangles(boxes, image.size)
    stem = f"images/{i}-{'mirror' if mirrored else 'original'}"
    original = f"{stem}.png"
    image.save(out / original)
    views = {"direct": [original]}
    for view in ("duplicate", "pair"):
        path = f"{stem}-{view}.png"
        render(image, frames[view]).save(out / path)
        views[view] = [original, path]
    return views


def build(
    root: Path, archive: ZipFile, records: list[Record], source: Path | None
) -> Record:
    pool = candidates(archive, records)
    locations = _locations(root, pool, archive, source)
    accepted = []
    ties = 0
    for p, loc in zip(pool, locations, strict=True):
        t, r = loc["target"], loc["reference"]
        if t is None or r is None:
            continue
        # Historical strict comparison: an exact tie is classified as not-left.
        delta = (t[0] + t[2]) - (r[0] + r[2])
        if (delta < 0) == p.a_left:
            accepted.append((p, loc))
            ties += int(delta == 0)
    validation = validation_indices([p for p, _ in accepted])
    rng = random.Random(SEED)
    out = root / "data/train"
    (out / "images").mkdir(parents=True, exist_ok=True)
    buckets: dict[tuple[str, str], list[Record]] = {}
    for index, (p, loc) in enumerate(accepted):
        split = "validation" if index in validation else "train"
        with Image.open(io.BytesIO(archive.read(p.image))) as im:
            image = im.convert("RGB")
        for mirrored in (False, True):
            views = _views(out, index, image, loc, mirrored)
            for kind, question, letter in questions(p, mirrored):
                for variant, swap in (
                    ("fixed", False),
                    ("shuffled", rng.random() < 0.5),
                ):
                    answer = flip(letter) if swap else letter
                    prompt = swap_options(question) if swap else question
                    for view, images in views.items():
                        chat = messages(prompt, len(images) == 2)
                        chat.append({"role": "assistant", "content": answer})
                        meta = {
                            "id": f"{index}_{kind}_{'m' if mirrored else 'o'}_{view}",
                            "pair": index,
                            "question_type": kind,
                            "mirrored": mirrored,
                            "view": view,
                            "options_swapped": swap,
                            "answer": answer,
                        }
                        buckets.setdefault((variant, split), []).append(
                            {"images": images, "messages": chat, "meta": meta}
                        )
    files = {name for batch in buckets.values() for r in batch for name in r["images"]}
    counts = {}
    for (variant, split), batch in buckets.items():
        random.Random(SEED).shuffle(batch)
        name = f"{variant}/{split}.jsonl"
        counts[name] = len(batch)
        write(out / name, batch)
        files.add(name)
    write(out / "checksums.json", {k: digest(out / k) for k in sorted(files)})
    return {
        "candidates": len(pool),
        "retained": len(accepted),
        "retained_ties": ties,
        "validation_pairs": len(validation),
        "counts": counts,
        "checksums": digest(out / "checksums.json"),
    }
