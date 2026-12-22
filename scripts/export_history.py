"""Rebuild the portable evidence from a local copy of the original experiment.

Run from the repository root with the package installed. No trainer, adapter,
private command line, raw reasoning trace or absolute path is copied.
"""

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from vlm_spatial.data.io import digest, rows
from vlm_spatial.data.spinbench import LABEL_HASH, SPLIT_HASHES
from vlm_spatial.evaluation.archive import MAIN, MODELS, SEEDS, Row, load, read_json
from vlm_spatial.inference.engine import tensor_count
from vlm_spatial.inference.questions import names, parse_answer, swap_options

RUNS = {
    "main": "evaluation-100",
    "frozen": "followup-format",
    "fixed": "followup-lora-fixed-lr1e-05",
    "shuffled": "followup-lora-shuffled-lr1e-05",
    "fixed_lr1e-4": "followup-lora-fixed",
    "shuffled_lr1e-4": "followup-lora-shuffled",
}


def save(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def check_split(data: Path, protocol: Row) -> tuple[list[Row], dict[str, str]]:
    info = read_json(data / "manifest.json")
    source = data / "raw/test.jsonl"
    require(digest(source) == info["source_sha256"], "Dataset revision changed")
    raw = {
        r["metadata"]["index"]: r
        for r in rows(source)
        if r["metadata"]["task_type"] == info["task"]
    }
    label_file = data / "labels/answers.jsonl"
    require(digest(label_file) == LABEL_HASH, "Historical labels changed")
    labels = {r["id"]: r["answer"] for r in rows(label_file)}
    dev = set()
    for split, field in (("dev", "development"), ("eval", "evaluation")):
        path = data / f"splits/{split}.jsonl"
        require(
            digest(path) == protocol[field + "_manifest_sha256"] == SPLIT_HASHES[split],
            "Split changed",
        )
        samples = rows(path)
        for item in samples:
            q = item["id"]
            expected = raw[q]
            require(
                item["question"] == expected["problem"]
                and [item["image"]] == expected["images"]
                and labels[q] == expected["answer"],
                "Question, image or label differs from source",
            )
            name = item["image"]
            checksum = digest(data / name)
            require(checksum == info["image_sha256"][name], "Changed source image")
            keys = {("base", q.split("_")[0]), ("image", checksum)}
            if split == "dev":
                dev.update(keys)
            else:
                require(dev.isdisjoint(keys), "Development overlap")
    return samples, labels


def mapping(source: Path, dest: Path, samples: list[Row]) -> list[Row]:
    main = source / "outputs/evaluation-100"
    box_rows = rows(main / "boxes.jsonl")
    crop_rows = rows(main / "crops.jsonl")
    boxes = {r["id"]: r for r in box_rows}
    crops = {(r["id"], r["mode"]): r for r in crop_rows}
    require(
        len(box_rows) == len(boxes) == len(samples)
        and len(crop_rows) == len(crops) == len(samples) * len(MAIN[2:]),
        "Incomplete grounding inputs",
    )
    images: dict[str, str] = {}
    items = []
    for n, sample in enumerate(samples, 1):
        q = sample["id"]
        item = boxes[q]
        name = sample["image"]
        image_id = images.setdefault(name, f"i{len(images) + 1:03}")
        original = source / "data" / name
        with Image.open(original) as image:
            require(
                image.format == "PNG"
                and not image.info
                and list(image.size) == item["image_size"],
                "Unexpected image metadata or size",
            )
        path = f"images/{image_id}.png"
        (dest / path).write_bytes(original.read_bytes())
        side = re.search(r"which object is on the (left|right)", sample["question"])
        require(
            names(sample["question"]) == (item["target"], item["reference"]),
            "Role labels changed",
        )
        role = item["question_type"]
        require(
            (side is not None) == (role == "object_choice") and item["image"] == name,
            "Question/image mismatch",
        )
        windows = {m: crops[q, m] for m in MAIN[2:]}
        for crop in windows.values():
            require(digest(source / crop["file"]) == crop["sha256"], "Crop changed")
        items.append(
            {
                "id": f"q{n:03}",
                "source_id": q,
                "image_id": image_id,
                "image_path": "data/recorded/" + path,
                "type": role,
                "side": side[1] if side else None,
                "question": sample["question"].removeprefix("<image>\n"),
                "target": item["target"],
                "reference": item["reference"],
                "size": item["image_size"],
                "boxes": item["boxes_pixels"],
                "crops": {m: c["rect"] for m, c in windows.items()},
                "localization_s": item["call_seconds"],
                "crop_s": {m: c["crop_seconds"] for m, c in windows.items()},
            }
        )
    return items


def predictions(
    source: Path, dest: Path, protocol: Row, samples: list[Row], items: list[Row]
) -> Row:
    ids = {s["id"]: i for i, s in enumerate(samples)}
    hashes = {}
    with (dest / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "run",
                "view",
                "swapped",
                "id",
                "seed",
                "final",
                "finish",
                "call_s",
                "tokens",
                "memory_gb",
            ]
        )
        for model, directory in RUNS.items():
            run = source / "outputs" / directory
            cfg = read_json(run / "run_config.json")
            require(
                cfg["status"] == "complete"
                and cfg["sample_ids"] == list(ids)
                and cfg["base_seeds"] == list(SEEDS)
                and cfg["identity"]["manifest_sha256"]
                == protocol["evaluation_manifest_sha256"],
                "Mismatched experiment grid",
            )
            path = run / "predictions.jsonl"
            hashes[model] = digest(path)
            for r in rows(path):
                pos = ids[r["id"]]
                q = items[pos]
                question = samples[pos]["question"]
                swap = r["mode"].endswith("_swap")
                view = r["mode"].removesuffix("_swap")
                require(
                    r["status"] == "ok"
                    and r["seed"] == r["base_seed"] + pos
                    and r["enable_thinking"] == (view == "thinking")
                    and r["settings"] == protocol["generation_settings"],
                    "Inference protocol changed",
                )
                require(
                    r["image"] == samples[pos]["image"]
                    and r["original_question"] == question
                    and r["question_type"] == q["type"],
                    "Inconsistent trial input",
                )
                if model != "main":
                    require(
                        r["view"] == view
                        and r["options_swapped"] == swap
                        and r["shown_question"]
                        == (swap_options(question) if swap else question),
                        "Invalid option swap",
                    )
                # Retain the exact final letter, discarding any intermediate reasoning.
                raw = parse_answer(r["raw_output"], thinking=view == "thinking") or ""
                require(
                    raw != "" or r["finish_reason"] == "length",
                    "Unexpected output format",
                )
                out.writerow(
                    [
                        model,
                        view,
                        int(swap),
                        q["id"],
                        r["base_seed"],
                        raw,
                        r["finish_reason"],
                        r["call_seconds"],
                        r["generation_tokens"],
                        r["peak_memory_gb"],
                    ]
                )
    return {
        "dataset": protocol["dataset"],
        "model": protocol["model"]["id"],
        "model_revision": protocol["model"]["revision"],
        "environment": protocol["environment"],
        "generation": protocol["generation_settings"],
        "seed_offsets": "Zero-based evaluation position added to the base seed.",
        "base_seeds": list(SEEDS),
        "evaluation_sha256": protocol["evaluation_manifest_sha256"],
        "raw_predictions_sha256": hashes,
    }


def training(source: Path) -> Row:
    out = source / "outputs"
    data = source / "data/train"
    summary = []
    losses: list[Row] = []
    for model in MODELS[1:]:
        name = RUNS[model].removeprefix("followup-")
        folder = out / name
        record = read_json(folder / "training.json")
        variant = record["variant"]
        weights = folder / "adapters.safetensors"
        checksum = digest(weights)
        require(
            record["adapter_sha256"]
            == checksum
            == read_json(out / RUNS[model] / "adapter.json")["adapter_sha256"],
            "Inconsistent adapter",
        )
        require(
            record["manifest_sha256"] == digest(data / "manifest.json"),
            "Changed data manifest",
        )
        sizes = {}
        pairs: dict[str, set[int]] = {}
        for split in ("train", "validation"):
            file = data / variant / (split + ".jsonl")
            require(
                digest(file) == record["data_sha256"][file.name],
                "Changed training split",
            )
            part = rows(file)
            pairs[split] = {r["meta"]["pair"] for r in part}
            sizes[split] = len(part)
        require(
            pairs["train"].isdisjoint(pairs["validation"]),
            "Pair overlap between training and validation",
        )
        cfg = record["settings"]
        require(
            variant == model.split("_")[0]
            and cfg["learning_rate"] == (1e-4 if "_lr" in model else 1e-5),
            "Mislabeled adapter",
        )
        log = (folder / "train.log").read_text(encoding="utf-8")
        params = re.findall(
            r"trainable params: ([\d.]+) M .*all params: ([\d.]+) M", log
        )
        require(len(params) == 1, "Missing or repeated parameter report")
        tuned, total = [round(float(v) * 1e6) for v in params[0]]
        require(tuned == tensor_count(weights), "Parameter count mismatch")
        duration = (
            datetime.fromisoformat(record["completed_at"])
            - datetime.fromisoformat(record["started_at"])
        ).total_seconds()
        for pattern, split in [
            (r"optimizer_step=([\d,]+), train_loss=([\d.e+-]+)", "train"),
            (r"Validation \(iteration (\d+)\):\s+val_loss=([\d.e+-]+)", "validation"),
        ]:
            trace = re.findall(pattern, log)
            require(
                bool(trace)
                and int(trace[-1][0].replace(",", ""))
                == sizes["train"] * cfg["epochs"],
                "Incomplete loss trace",
            )
            losses.extend(
                {
                    "model": model,
                    "split": split,
                    "step": int(step.replace(",", "")),
                    "loss": float(loss),
                }
                for step, loss in trace
            )
        summary.append(
            {
                "model": model,
                "learning_rate": cfg["learning_rate"],
                "rank": cfg["lora_rank"],
                "alpha": cfg["lora_alpha"],
                "seed": cfg["seed"],
                "epochs": cfg["epochs"],
                "batch_size": cfg["batch_size"],
                "train_rows": sizes["train"],
                "validation_rows": sizes["validation"],
                "train_pairs": len(pairs["train"]),
                "validation_pairs": len(pairs["validation"]),
                "wall_s": duration,
                "peak_memory_gb": max(
                    map(float, re.findall(r"peak_memory=([\d.]+)", log))
                ),
                "trainable_params": tuned,
                "trainer_total_params": total,
                "adapter_bytes": weights.stat().st_size,
                "adapter_sha256": checksum,
            }
        )
    checks = []
    for model, tag in zip(
        MODELS,
        ("frozen", "lora-fixed-lr1e-05", "lora-shuffled-lr1e-05", "fixed", "shuffled"),
        strict=True,
    ):
        for variant, split in [("shuffled", "validation")] + (
            [(tag, "train")] if "_lr" in model else []
        ):
            checks_file = out / f"label-check-{tag}-{variant}-{split}.json"
            trials = read_json(checks_file)
            source_labels = {
                r["meta"]["id"]: r["meta"]["answer"]
                for r in rows(data / variant / (split + ".jsonl"))
            }
            require(
                len(source_labels) == len(trials)
                and source_labels == {r["id"]: r["answer"] for r in trials},
                "Synthetic labels changed",
            )
            require(
                all(r["raw"] in ("A", "B") for r in trials),
                "Unexpected synthetic output",
            )
            checks.append(
                {
                    "model": model,
                    "variant": variant,
                    "split": split,
                    "n": len(trials),
                    "correct": sum(r["raw"] == r["answer"] for r in trials),
                    "predicted_B": sum(r["raw"] == "B" for r in trials),
                }
            )
    return {"runs": summary, "losses": losses, "checks": checks}


def export(source: Path, root: Path) -> None:
    """Stage and validate first. Never overwrite an unrelated evidence directory."""
    destination = root / "data/recorded"
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a destination outside the original experiment")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        staging = Path(scratch)
        _build(source, staging)
        candidate = staging / "data/recorded"
        if destination.exists():
            load(root)
            if digest(candidate / "sha256.json") != digest(destination / "sha256.json"):
                raise ValueError(
                    "Different archive already present. Use a new --output."
                )
        else:
            candidate.rename(destination)


def _build(source: Path, root: Path) -> None:
    dest = root / "data/recorded"
    (dest / "images").mkdir(exist_ok=True, parents=True)
    protocol = read_json(source / "final_config.json")
    samples, labels = check_split(source / "data", protocol)
    items = mapping(source, dest, samples)
    save(dest / "mapping.json", items)
    save(dest / "labels.json", {q["id"]: labels[q["source_id"]] for q in items})
    save(dest / "provenance.json", predictions(source, dest, protocol, samples, items))
    save(dest / "training.json", training(source))
    files = [
        "mapping.json",
        "labels.json",
        "training.json",
        "predictions.csv",
        "provenance.json",
    ]
    files += sorted({f"images/{q['image_id']}.png" for q in items})
    save(dest / "sha256.json", {name: digest(dest / name) for name in files})
    questions, records = load(root)
    print(f"Verified {len(questions)} questions and {len(records):,} answers.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Original experiment directory (read only)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("."), help="Destination project root"
    )
    args = parser.parse_args()
    export(args.source, args.output)
