"""Portable evidence and paired inference for the locked photograph experiment."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data.io import Record, digest, verify, write
from .inference.questions import parse_answer
from .statistics import GroupedBootstrap
from .transfer import CONFIG, MODELS, PHOTOS, VIEWS, Photo, photos, protocol

ARCHIVE = Path("data/transfer")
MEASURES = (
    "prepare_s",
    "generate_s",
    "parse_s",
    "seconds",
    "peak_gb",
    "generated_tokens",
)


def export_photos(root: Path, source: Path, dest: Path) -> None:
    """Export only measured fields. Reject partial or misaligned per-image blocks."""
    cfg = protocol()
    cohort = photos(root / "whatsup", cfg)
    spec = json.loads((source / "spec.json").read_bytes())
    if spec["protocol"] != digest(CONFIG):
        raise ValueError("Protocol mismatch")
    records = []
    runs = {}
    for model in MODELS:
        folder = source / model
        runs[model] = [
            json.loads(p.read_bytes()) for p in sorted(folder.glob("load-*.json"))
        ]
        if not runs[model] or len(list(folder.glob("[0-9]*.json"))) != len(cohort):
            raise ValueError(f"Incomplete results for {model}")
        for i, photo in enumerate(cohort):
            item = json.loads((folder / f"{i:03}.json").read_bytes())
            if item["file"] != photo.file or set(item["calls"]) != set(VIEWS):
                raise ValueError("Wrong photo or intervention set")
            for view in VIEWS:
                call = item["calls"][view]
                if (
                    call["seed"] != cfg["seed"]
                    or parse_answer(call["raw"]) != call["answer"]
                ):
                    raise ValueError("Mismatched prediction")
                records.append(
                    {
                        "model": model,
                        "photo": i,
                        "view": view,
                        "answer": call["answer"],
                        **{field: call[field] for field in MEASURES},
                    }
                )
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "session.json", {"identity": spec, "loads": runs})
    write(dest / "cohort.jsonl", [vars(p) for p in cohort])
    write(dest / "responses.jsonl", records)
    write(
        dest / "sha256.json",
        {
            name: digest(dest / name)
            for name in ("session.json", "cohort.jsonl", "responses.jsonl")
        },
    )


def load_photos(
    folder: Path,
) -> tuple[list[Photo], dict[tuple[str, int, str], Record], Record]:
    cfg = protocol()
    checksums = json.loads((folder / "sha256.json").read_bytes())
    if set(checksums) != {"session.json", "cohort.jsonl", "responses.jsonl"}:
        raise ValueError("Unexpected transfer archive")
    for name, checksum in checksums.items():
        verify(folder / name, checksum)
    session = json.loads((folder / "session.json").read_bytes())
    loads = session.get("loads", {})
    if set(loads) != set(MODELS):
        raise ValueError("Missing model load timings")
    for model, entries in loads.items():
        if not isinstance(entries, list) or not entries:
            raise ValueError("Empty model load record")
        for item in entries:
            if (
                not isinstance(item, dict)
                or any(
                    type(item.get(k)) is not int or item[k] < 0
                    for k in ("parameters", "adapter_parameters", "adapter_bytes")
                )
                or item["parameters"] <= item["adapter_parameters"]
                or (item["adapter_parameters"] > 0) != (model != "frozen")
                or (item["adapter_bytes"] > 0) != (model != "frozen")
                or type(item.get("load_s")) not in (float, int)
                or not math.isfinite(item["load_s"])
                or item["load_s"] <= 0
            ):
                raise ValueError("Invalid model load record")
    identity = session["identity"]
    if (
        identity["protocol"] != digest(CONFIG)
        or identity["data"] != cfg["revision"]
        or identity["model"] != cfg["model_revision"]
        or identity["seed"] != cfg["seed"]
        or (
            folder.resolve() == ARCHIVE.resolve()
            and identity["adapters"] != cfg["historical_adapters"]
        )
    ):
        raise ValueError("Photo evaluation identity mismatch")
    cohort = [
        Photo(**json.loads(line))
        for line in (folder / "cohort.jsonl").read_text().splitlines()
    ]
    files = [r["file"] for r in json.loads(PHOTOS.read_bytes())]
    pairs = Counter((p.target, p.reference, p.gold) for p in cohort)
    if (
        len(cohort) != 206
        or [p.file for p in cohort] != files
        or len({p.target for p in cohort}) != 58
        or any(pairs[p.target, p.reference, k] != 1 for p in cohort for k in ("A", "B"))
        or any(("_left_of_" in p.file) != (p.gold == "A") for p in cohort)
    ):
        raise ValueError("Photo labels or group structure changed")
    trials = {}
    with (folder / "responses.jsonl").open() as fp:
        for line in fp:
            r = json.loads(line)
            m, i, v = r["model"], r["photo"], r["view"]
            if (
                m not in MODELS
                or type(i) is not int
                or not 0 <= i < len(cohort)
                or v not in VIEWS
                or (m, i, v) in trials
                or r["answer"] not in ("A", "B", None)
            ):
                raise ValueError("Bad photo trial")
            if (
                type(r.get("generated_tokens")) is not int
                or r["generated_tokens"] > cfg["max_tokens"]
                or any(
                    type(r.get(k)) not in (float, int)
                    or not math.isfinite(r[k])
                    or r[k] < 0
                    for k in MEASURES
                )
                or not math.isclose(r["seconds"], sum(r[k] for k in MEASURES[:3]))
                or r["seconds"] <= 0
                or r["peak_gb"] <= 0
            ):
                raise ValueError("Invalid photo timing or memory")
            trials[m, i, v] = r
    if len(trials) != len(MODELS) * len(cohort) * len(VIEWS):
        raise ValueError("Missing photo trial")
    return cohort, trials, session


def consistent(original: str | None, answer: str | None, view: str) -> bool:
    """Check semantic equivariance, allowing two consistently wrong answers."""
    if original is None or answer is None:
        return False
    return (original != answer) == (view in {"mirror", "reverse", "swap"})


def analyze_photos(folder: Path) -> dict[str, list[Record]]:
    cohort, index, session = load_photos(folder)
    cfg = protocol()
    subjects: dict[str, list[int]] = defaultdict(list)
    pairs: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, p in enumerate(cohort):
        subjects[p.target].append(i)
        pairs[p.target, p.reference].append(i)
    bs = GroupedBootstrap(
        list(subjects.values()), seed=cfg["bootstrap_seed"], draws=cfg["draws"]
    )
    measures: dict[str, dict[str, np.ndarray]] = {}
    n = len(cohort)
    contrasts = []
    timing = []
    results = []
    for m in MODELS:
        scores = {}
        original = [index[m, i, "original"]["answer"] for i in range(n)]
        for view in VIEWS:
            pred = [index[m, i, view]["answer"] for i in range(n)]
            scores[view] = np.array(
                [a == p.label(view) for a, p in zip(pred, cohort, strict=True)],
                dtype=float,
            )
            if view != "original":
                scores[view + "_consistency"] = np.array(
                    [
                        consistent(a, b, view)
                        for a, b in zip(original, pred, strict=True)
                    ],
                    dtype=float,
                )
        scores["both_orders"] = scores["original"] * scores["swap"]
        scores["all_five"] = np.prod([scores[v] for v in VIEWS], axis=0)
        # Each pair has two photos, so repeating its binary outcome twice preserves equal weights.
        placements = np.zeros(n)
        for pos in pairs.values():
            placements[pos] = scores["original"][pos].prod()
        scores["both_placements"] = placements
        measures[m] = scores
        for metric, values in scores.items():
            total = 103 if metric == "both_placements" else n
            ci = bs.estimate(values[:, None])
            results.append(
                {
                    "model": m,
                    "metric": metric,
                    "successes": round(values.mean() * total),
                    "n": total,
                    "rate": ci.estimate,
                    "low": ci.low,
                    "high": ci.high,
                    "letter_B": sum(
                        index[m, i, metric]["answer"] == "B" for i in range(n)
                    )
                    if metric in VIEWS
                    else None,
                    "invalid": sum(
                        index[m, i, metric]["answer"] is None for i in range(n)
                    )
                    if metric in VIEWS
                    else None,
                }
            )
        calls = [index[m, i, v] for i in range(n) for v in VIEWS]
        loads = session["loads"][m]
        latency = np.array([c["seconds"] for c in calls])
        timing.append(
            {
                "model": m,
                "calls": len(calls),
                "loads": len(loads),
                "mean_load_s": np.mean([entry["load_s"] for entry in loads]),
                **{
                    k: loads[0][k]
                    for k in ("parameters", "adapter_parameters", "adapter_bytes")
                },
                **{f"mean_{k}": np.mean([c[k] for c in calls]) for k in MEASURES[:3]},
                "mean_s": latency.mean(),
                "p50_s": np.median(latency),
                "p95_s": np.quantile(latency, 0.95),
                "peak_gb": max(c["peak_gb"] for c in calls),
                "calls_per_s": 1 / latency.mean(),
                "tokens_per_s": sum(c["generated_tokens"] for c in calls)
                / latency.sum(),
            }
        )
    for m, base in (("fixed", "frozen"), ("shuffled", "frozen"), ("shuffled", "fixed")):
        for metric, values in measures[m].items():
            prior = measures[base][metric]
            ci = bs.paired(values[:, None], prior[:, None])
            contrasts.append(
                {
                    "first": m,
                    "second": base,
                    "metric": metric,
                    "difference_pp": 100 * ci.estimate,
                    "low_pp": 100 * ci.low,
                    "high_pp": 100 * ci.high,
                    "groups": bs.groups,
                    "draws": bs.draws,
                    "seed": bs.seed,
                }
            )
    return {"transfer": results, "transfer_paired": contrasts, "efficiency": timing}


def replay_photos(
    folder: Path = ARCHIVE, out: Path = Path("results"), *, figures: bool = True
) -> list[Record]:
    tables = analyze_photos(folder)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        for row in rows:
            for key, value in row.items():
                if isinstance(value, (float, np.floating)):
                    row[key] = round(float(value), 9) or 0.0
        with (out / f"{name}.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (out / "transfer.json").write_text(
        json.dumps(tables, indent=2, allow_nan=False) + "\n"
    )
    if figures:
        draw(tables["transfer"], out.parent / "assets/transfer.png")
    return [r for r in tables["transfer"] if r["metric"] == "both_orders"]


def draw(rows: list[Record], dest: Path) -> None:
    from .visualization import COLORS, INK, NAMES, _axis, _canvas

    metrics = [
        "both_orders",
        "original",
        "swap",
        "mirror",
        "reverse",
        "paraphrase",
        "both_placements",
        "all_five",
    ]
    labels = [
        "Both orders",
        "Original",
        "Swapped",
        "Mirrored",
        "Roles reversed",
        "Paraphrased",
        "Both placements",
        "All five",
    ]
    fig = _canvas(
        "Do the answers transfer to photographs?",
        "What’sUp  /  206 photos  ·  Accuracy with 95% intervals grouped by target noun",
        6.2,
    )
    ax = fig.add_axes((0.19, 0.15, 0.765, 0.59))
    _axis(ax, "x")
    for j, m in enumerate(MODELS):
        params = {r["metric"]: r for r in rows if r["model"] == m}
        scores = [params[k]["rate"] * 100 for k in metrics]
        lows = [params[k]["low"] * 100 for k in metrics]
        highs = [params[k]["high"] * 100 for k in metrics]
        ax.errorbar(
            scores,
            np.arange(len(labels)) + (j - 1) * 0.24,
            xerr=[np.subtract(scores, lows), np.subtract(highs, scores)],
            label=NAMES[j],
            fmt=("o", "s", "^")[j],
            color=COLORS[j],
            capsize=2.8,
            elinewidth=1.6,
            markersize=6,
        )
    ax.set_yticks(range(len(labels)), labels, color=INK)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(0, 101, 20), [f"{k}%" for k in range(0, 101, 20)])
    ax.set_xlim(-1, 101)
    ax.legend(
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0, 1.04),
        loc="lower left",
        borderaxespad=0,
    )
    fig.text(
        0.04,
        0.038,
        "Both placements requires correct answers on two distinct photos of the same object pair (103 pairs).",
        fontsize=10,
        color=INK,
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest, dpi=180, metadata={"Software": None})
