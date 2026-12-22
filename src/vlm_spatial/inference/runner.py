"""Fresh inference with frozen localization and one recoverable file per prediction."""

import gc
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from PIL import Image

from ..data.io import (
    Record,
    cache,
    checked_examples,
    digest,
    exclusive,
    fingerprint,
    pins,
    rows,
    verify,
    verify_model,
    write,
)
from ..data.spinbench import LABEL_HASH, SEED, load_inputs
from ..grounding import VIEWS, rectangles, render
from ..statistics import GroupedBootstrap, components
from .engine import SAMPLING, MLXModel
from .questions import PREFIX, flip, names, parse_answer, swap_options

LOG = logging.getLogger(__name__)
MAIN = ("direct", "thinking", *VIEWS)
CONTROL = ("direct", "pair", "duplicate")
SEEDS = (SEED, SEED + 1000, SEED + 2000)


@dataclass(frozen=True)
class Job:
    sample: str
    image: Path
    question: str
    view: str
    swap: bool
    base: int
    seed: int
    extra: Path | None = None

    @property
    def key(self) -> str:
        return f"{self.sample}-{self.view}-{int(self.swap)}-{self.base}"


def plan(data: Path, suite: str, smoke: bool) -> tuple[list[Record], list[Job]]:
    if suite == "validation":
        folder = data / "train"
        saved = checked_examples(folder, "shuffled", "validation")
        jobs = []
        for row in saved[:2] if smoke else saved:
            images = [folder / name for name in row["images"]]
            q = row["messages"][1]["content"].removeprefix(PREFIX)
            jobs.append(
                Job(
                    row["meta"]["id"],
                    images[0],
                    q,
                    row["meta"]["view"],
                    False,
                    SEED,
                    SEED,
                    images[1] if len(images) > 1 else None,
                )
            )
        return [], jobs
    if suite not in ("main", "swap"):
        raise ValueError("Unknown evaluation suite")
    questions = load_inputs(data, "dev" if smoke else "eval")
    if smoke:
        questions = questions[:1]
    modes = (
        [(view, False) for view in MAIN]
        if suite == "main"
        else [(view, swap) for swap in (False, True) for view in CONTROL]
    )
    jobs = []
    for base in SEEDS[:1] if smoke else SEEDS:
        for i, row in enumerate(questions):
            start = i % len(modes)
            for view, swap in modes[start:] + modes[:start]:
                text = row["question"]
                jobs.append(
                    Job(
                        row["id"],
                        data / row["image"],
                        swap_options(text) if swap else text,
                        view,
                        swap,
                        base,
                        base + i,
                    )
                )
    return questions, jobs


def _ground(root: Path, questions: list[Record], signature: str) -> dict[str, Record]:
    """Adapters and the frozen model always see the same predicted regions."""
    entries = {}
    engine = None
    for i, row in enumerate(questions):
        sample = row["id"]
        path = root / "localizations" / signature / f"{sample}.json"
        key = f"{signature}-{sample}"
        if path.exists():
            entries[sample] = cache(path, key)
            continue
        if engine is None:
            engine = MLXModel(root / "model")
        with Image.open(root / "data" / row["image"]) as src:
            result = engine.locate(
                src.convert("RGB"), *names(row["question"]), SEED + i
            )
        entries[sample] = cache(path, key, result)
        LOG.info("Localized %d/%d", i + 1, len(questions))
    return entries


def _inputs(
    job: Job, boxes: dict[str, Record]
) -> tuple[Image.Image, Image.Image | None]:
    with Image.open(job.image) as src:
        image = src.convert("RGB")
    if job.extra:
        with Image.open(job.extra) as aux:
            return image, aux.convert("RGB")
    if job.sample in boxes and job.view not in ("direct", "thinking"):
        rect = rectangles(boxes[job.sample], image.size)[job.view]
        return image, render(image, rect)
    return image, None


def _score(
    data: Path, suite: str, questions: list[Record], trials: list[Record]
) -> Record:
    """Join answers only after all predictions have been written."""
    if suite == "validation":
        labels = {
            r["meta"]["id"]: r["meta"]["answer"]
            for r in checked_examples(data / "train", "shuffled", "validation")
        }
    else:
        key = data / "labels/answers.jsonl"
        verify(key, LABEL_HASH)
        labels = {r["id"]: r["answer"] for r in rows(key)}
    by_mode: dict[str, list[Record]] = defaultdict(list)
    for t in trials:
        label = labels[t["id"]]
        t["correct"] = t["answer"] == (flip(label) if t["swap"] else label)
        by_mode[t["view"] + ("_swap" if t["swap"] else "")].append(t)
    results: Record = {}
    bootstrap = None
    if len(questions) > 1:
        groups = components([(r["id"], r["image"]) for r in questions])
        bootstrap = GroupedBootstrap(groups)
    for mode, items in by_mode.items():
        result = {
            "trials": len(items),
            "accuracy": sum(t["correct"] for t in items) / len(items),
            "invalid": sum(t["answer"] is None for t in items),
            "answer_b_rate": sum(t["answer"] == "B" for t in items) / len(items),
            "mean_call_s": sum(t["seconds"] for t in items) / len(items),
        }
        results[mode] = result
        if bootstrap:
            matrix: dict[str, list[int]] = defaultdict(list)
            for t in items:
                matrix[t["id"]].append(int(t["correct"]))
            ci = bootstrap.estimate([matrix[r["id"]] for r in questions])
            results[mode].update(ci_low=ci.low, ci_high=ci.high)
        if mode.endswith("_swap"):
            pairs = list(zip(by_mode[mode.removesuffix("_swap")], items, strict=True))
            if any((a["id"], a["seed"]) != (b["id"], b["seed"]) for a, b in pairs):
                raise ValueError("Unpaired option-swap records")
            result["both_correct"] = sum(
                a["correct"] and b["correct"] for a, b in pairs
            ) / len(items)
            result["consistency"] = sum(
                a["answer"] is not None and flip(a["answer"]) == b["answer"]
                for a, b in pairs
            ) / len(items)
    return results


def _identity(suite: str, adapter: Path | None, smoke: bool, data: Path) -> Record:
    code = Path(__file__).parent
    spec: Record = {
        "dataset": pins()["dataset"]["revision"],
        "model": pins()["model"]["revision"],
        "runtime": {
            pkg: version(pkg) for pkg in ("mlx", "mlx-vlm", "transformers", "Pillow")
        },
        "source": {
            name: digest(code / name)
            for name in (
                "engine.py",
                "questions.py",
                "runner.py",
                "../grounding/__init__.py",
            )
        },
        "suite": suite,
        "smoke": smoke,
        "base_seeds": list(SEEDS[:1] if smoke or suite == "validation" else SEEDS),
        "sampling": {**SAMPLING, "max_tokens": 2048},
    }
    if suite == "validation":
        spec["sampling"] = {"temperature": 0, "top_p": 1.0, "max_tokens": 8}
        spec["examples_sha256"] = digest(data / "train/checksums.json")
    if adapter:
        metadata = adapter / "training.json"
        if metadata.exists():
            record = json.loads(metadata.read_bytes())
            verify(adapter / "adapters.safetensors", record["adapter_sha256"])
            if "config_sha256" in record:
                verify(adapter / "adapter_config.json", record["config_sha256"])
        spec["adapter"] = {
            name: digest(adapter / name)
            for name in ("adapters.safetensors", "adapter_config.json")
        }
    return spec


def evaluate(
    root: Path = Path(".local"),
    suite: str = "main",
    adapter: Path | None = None,
    smoke: bool = False,
    output: Path | None = None,
) -> Record:
    """Resume an identical run automatically; changed inputs require a different output."""
    data = root / "data"
    with exclusive(root):
        questions, jobs = plan(data, suite, smoke)
        verify_model(root / "model")
        spec = _identity(suite, adapter, smoke, data)
        signature = fingerprint(spec)
        store = (root / "smoke" if smoke else root) / "evaluation"
        out = output or store / suite / (adapter.name if adapter else "frozen")
        meta = out / "identity.json"
        if meta.exists() and json.loads(meta.read_bytes()) != spec:
            raise ValueError("Cannot mix different runs. Select a new --output.")
        if not meta.exists() and out.exists() and any(out.iterdir()):
            raise ValueError("Refusing to overwrite an unrelated evaluation directory")
        write(meta, spec)
        entries = out / "jobs"
        expected = {job.key for job in jobs}
        if len(expected) != len(jobs) or any(
            p.stem not in expected for p in entries.glob("*.json")
        ):
            raise ValueError("Unexpected or duplicate job identity")
        missing = [job for job in jobs if not (entries / f"{job.key}.json").exists()]
        if missing:
            grounding = {
                k: v
                for k, v in spec.items()
                if k not in ("adapter", "suite", "sampling")
            }
            boxes = _ground(root, questions, fingerprint(grounding))
            gc.collect()
            model = MLXModel(root / "model", adapter)
            write(
                out / f"load-{len(jobs) - len(missing)}.json",
                {
                    "model_load_s": model.load_seconds,
                    "parameters": model.parameters,
                    "adapter_parameters": model.adapter_parameters,
                    "adapter_bytes": model.adapter_bytes,
                },
            )
            if questions:
                for view in ("direct", "pair"):
                    first = next(job for job in jobs if job.view == view)
                    image, crop = _inputs(first, boxes)
                    model.predict(
                        image, first.question, crop, max_tokens=8, greedy=True
                    )
            for n, job in enumerate(missing, 1):
                started = perf_counter()
                image, crop = _inputs(job, boxes)
                views_s = perf_counter() - started
                result = model.predict(
                    image,
                    job.question,
                    crop,
                    seed=job.seed,
                    thinking=job.view == "thinking",
                    max_tokens=spec["sampling"]["max_tokens"],
                    greedy=suite == "validation",
                )
                result.update(
                    id=job.sample,
                    view=job.view,
                    swap=job.swap,
                    base=job.base,
                    view_prepare_s=views_s,
                )
                cache(entries / f"{job.key}.json", signature + job.key, result)
                if n == 1 or n % 10 == 0 or n == len(missing):
                    LOG.info(
                        "%s: %d/%d", suite, n + len(jobs) - len(missing), len(jobs)
                    )
        trials = []
        for job in jobs:
            row = cache(entries / f"{job.key}.json", signature + job.key)
            if row["seed"] != job.seed or row["answer"] != parse_answer(
                row["raw"], job.view == "thinking"
            ):
                raise ValueError("Saved answer or seed disagrees with the protocol")
            trials.append(row)
        write(out / "predictions.jsonl", trials)
        metrics = _score(data, suite, questions, trials)
        write(out / "scores.jsonl", trials)
        summary = {
            "suite": suite,
            "smoke": smoke,
            "predictions": len(trials),
            "metrics": metrics,
            "accuracy": sum(t["correct"] for t in trials) / len(trials)
            if suite == "validation"
            else None,
            "identity": signature,
            "output": str(out),
        }
        write(out / "summary.json", summary)
        return summary
