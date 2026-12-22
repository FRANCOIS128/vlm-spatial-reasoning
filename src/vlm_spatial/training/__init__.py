"""Small, local MLX-VLM SFT jobs with isolated attempts and durable metric reports."""

import json
import logging
import math
import platform
import shutil
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import yaml

from ..data import prepare
from ..data.io import Record, digest, exclusive, pins, verify, verify_model, write
from ..inference.engine import tensor_count

DEFAULT_CONFIG = Path("configs/training/lora.yaml")


@dataclass(frozen=True)
class LoRA:
    rank: int
    alpha: float
    dropout: float
    learning_rate: float
    seed: int
    epochs: int
    save_every: int

    @classmethod
    def read(cls, path: Path) -> "LoRA":
        try:
            cfg = cls(**yaml.safe_load(path.read_text(encoding="utf-8")))
        except (TypeError, yaml.YAMLError) as exc:
            raise ValueError("Invalid or missing LoRA configuration fields") from exc
        if (
            any(
                type(v) is not int or v < 1
                for v in (cfg.rank, cfg.epochs, cfg.save_every)
            )
            or type(cfg.seed) is not int
            or not 0 <= cfg.seed < 2**32
            or any(
                type(v) not in (int, float) or not math.isfinite(v)
                for v in (cfg.alpha, cfg.dropout, cfg.learning_rate)
            )
            or cfg.alpha <= 0
            or not 0 <= cfg.dropout < 1
            or cfg.learning_rate <= 0
        ):
            raise ValueError("Invalid LoRA hyperparameters")
        if cfg.learning_rate >= 1e-4:
            logging.getLogger(__name__).warning(
                "Both historical 1e-4 runs failed the swap control. The default is 1e-5."
            )
        return cfg


class Reports:
    """MLX-VLM callback. Preserve exact values before console formatting."""

    def __init__(self, path: Path):
        self.path = path
        self.history: list[Record] = []

    def on_train_loss_report(self, train_info: Record) -> None:
        self.history.append(train_info)
        write(self.path, self.history)

    def on_val_loss_report(self, val_info: Record) -> None:
        self.history.append(val_info)
        write(self.path, self.history)


def _datasets(
    folder: Path, variant: str, staging: Path, smoke: bool
) -> tuple[int, int]:
    from ..data.io import checked_examples

    counts = []
    for split in ("train", "validation"):
        batch = checked_examples(folder, variant, split)
        if smoke:
            batch = batch[:2]
        # These machine-specific paths exist only inside a private attempt directory.
        for example in batch:
            example["images"] = [str((folder / f).resolve()) for f in example["images"]]
        write(staging / f"{split}.jsonl", batch)
        counts.append(len(batch))
    return counts[0], counts[1]


def checkpoint(out: Path, total: int) -> tuple[Path | None, int]:
    """Find the latest complete numbered checkpoint, keeping earlier attempts intact."""
    best: Path | None = None
    steps = 0
    for path in sorted(out.glob("attempt-*/[0-9]*_adapters.safetensors")):
        offset = json.loads((path.parent / "start.json").read_bytes())[
            "steps_completed"
        ]
        completed = offset + int(path.name.split("_")[0])
        if steps < completed < total and (path.parent / "adapter_config.json").exists():
            # A crash while saving can leave a valid JSON header but missing tensor bytes.
            with path.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                if not 0 < n < 100_000_000:
                    continue
                try:
                    header = json.loads(f.read(n))
                    end = max(
                        v["data_offsets"][1]
                        for k, v in header.items()
                        if k != "__metadata__"
                    )
                except (KeyError, ValueError, TypeError):
                    continue
                if f.tell() + end == path.stat().st_size:
                    steps, best = completed, path
    return best, steps


def _fit(
    root: Path,
    attempt: Path,
    settings: LoRA,
    count: int,
    val_n: int,
    steps: int,
    checkpoint_file: Path | None,
    smoke: bool,
) -> Record:
    import mlx.core as mx
    from mlx_vlm.train import parse_args, run

    flags = [
        "--model",
        str((root / "model").resolve()),
        "--data",
        str((attempt / "dataset").resolve()),
        "--train-mode",
        "sft",
        "--train-type",
        "lora",
        "--optimizer",
        "adamw",
        "--batch-size",
        "1",
        "--train-on-completions",
        "--grad-checkpoint",
        "--lora-rank",
        str(settings.rank),
        "--lora-alpha",
        str(settings.alpha),
        "--lora-dropout",
        str(settings.dropout),
        "--learning-rate",
        str(settings.learning_rate),
        "--seed",
        str(settings.seed),
        "--iters",
        str(steps),
        "--val-batches",
        str(val_n),
        "--steps-per-eval",
        str(count),
        "--steps-per-report",
        "1" if smoke else "20",
        "--steps-per-save",
        "1" if smoke else str(settings.save_every),
        "--output-path",
        str(attempt.resolve()),
    ]
    if checkpoint_file:
        flags.extend(["--resume-adapter-file", str(checkpoint_file.resolve())])
    callback = Reports(attempt / "loss.jsonl")
    args, config = parse_args(flags)
    mx.reset_peak_memory()
    start = perf_counter()
    run(args, config, training_callback=callback)
    mx.synchronize()
    elapsed = perf_counter() - start
    last_train = next(row for row in reversed(callback.history) if "train_loss" in row)
    last_validation = next(
        row for row in reversed(callback.history) if "val_loss" in row
    )
    return {
        "train_loss": last_train["train_loss"],
        "val_loss": last_validation["val_loss"],
        "val_token_accuracy": last_validation.get("val_token_accuracy"),
        "elapsed_s": elapsed,
        "examples_per_s": steps / elapsed,
        "peak_gb": mx.get_peak_memory() / 1e9,
    }


def train(
    root: Path = Path(".local"),
    variant: str = "fixed",
    config: Path = DEFAULT_CONFIG,
    smoke: bool = False,
    resume: bool = False,
) -> Record:
    """Train from scratch, or restart from adapter weights with a fresh optimizer."""
    if variant not in ("fixed", "shuffled"):
        raise ValueError("Unknown training variant")
    cfg = LoRA.read(config)
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise RuntimeError("LoRA training requires Apple Silicon and MLX")
    folder = root / "data/train"
    if not (folder / "checksums.json").exists():
        prepare(root, training=True)
    out = (root / "smoke" if smoke else root) / "adapters" / variant
    with exclusive(root):
        verify_model(root / "model")
        identity = {
            "settings": asdict(cfg),
            "smoke": smoke,
            "variant": variant,
            "model_revision": pins()["model"]["revision"],
            "dataset_revision": pins()["dataset"]["revision"],
            "source": digest(Path(__file__)),
            "dataset_sha256": digest(folder / "checksums.json"),
            "runtime": {
                name: version(name)
                for name in ("mlx", "mlx-vlm", "transformers", "pillow")
            },
        }
        record = out / "training.json"
        weights = out / "adapters.safetensors"
        existing = out / "identity.json"
        if existing.exists():
            if json.loads(existing.read_bytes()) != identity:
                raise ValueError("Training identity changed. Use a separate --root.")
            if record.exists():
                done = json.loads(record.read_bytes())
                verify(weights, done["adapter_sha256"])
                verify(out / "adapter_config.json", done["config_sha256"])
                return done
            if not resume:
                raise ValueError("Incomplete training attempt. Use --resume.")
        elif out.exists() and any(out.iterdir()):
            raise ValueError("Refusing to replace an unmanaged adapter")
        else:
            write(existing, identity)
        attempt = out / f"attempt-{len(list(out.glob('attempt-*'))) + 1:03d}"
        attempt.mkdir()
        n, val_n = _datasets(folder, variant, attempt / "dataset", smoke)
        total = n * (1 if smoke else cfg.epochs)
        previous, progress = checkpoint(out, total) if resume else (None, 0)
        start = {
            "steps_completed": progress,
            "steps_remaining": total - progress,
            "restart": "weights only" if previous else "fresh",
            "checkpoint": str(previous.relative_to(out)) if previous else None,
            "checkpoint_sha256": digest(previous) if previous else None,
        }
        write(attempt / "start.json", start)
        metrics = _fit(root, attempt, cfg, n, val_n, total - progress, previous, smoke)
        for name in ("adapters.safetensors", "adapter_config.json"):
            temp = out / f"{name}.partial"
            shutil.copyfile(attempt / name, temp)
            temp.replace(out / name)
        result = {
            **identity,
            **start,
            **metrics,
            "attempt": attempt.name,
            "starting_step": progress,
            "steps_completed": total,
            "steps_remaining": 0,
            "train_examples": n,
            "validation_examples": val_n,
            "adapter_bytes": weights.stat().st_size,
            "trainable_parameters": tensor_count(weights),
            "adapter_sha256": digest(weights),
            "config_sha256": digest(out / "adapter_config.json"),
        }
        write(record, result)
        return result
