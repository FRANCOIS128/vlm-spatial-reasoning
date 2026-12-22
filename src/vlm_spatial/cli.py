"""Command-line entry point for both CPU replay and Apple Silicon execution."""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

from .data.io import Record, digest
from .tracking import experiment, history


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vlm-spatial",
        description="Spatial VQA experiments. Run from the project root.",
    )
    commands = p.add_subparsers(dest="command", required=True)
    replay = commands.add_parser(
        "reproduce", help="Rebuild reports from archived predictions on CPU"
    )
    replay.add_argument(
        "--config", type=Path, default=Path("configs/evaluation/replay.yaml")
    )
    replay.add_argument("--no-figures", action="store_true")
    commands.add_parser(
        "smoke",
        help="Check the trial grid, transforms, scoring and a small bootstrap on CPU",
    )
    for name in ("serve", "demo"):
        web = commands.add_parser(
            name, help="Start the loopback API with the interactive viewer"
        )
        web.add_argument("--port", type=int, default=8000)
    for name in ("history", "compare"):
        ledger = commands.add_parser(
            name, help="List or compare local execution records"
        )
        ledger.add_argument("ids", nargs="+" if name == "compare" else "*")
        ledger.add_argument("--export", type=Path)
    live = argparse.ArgumentParser(add_help=False)
    live.add_argument(
        "--root",
        type=Path,
        default=Path(".local"),
        help="Private data, weights and outputs",
    )
    prepare = commands.add_parser(
        "prepare", parents=[live], help="Download or import verified assets"
    )
    prepare.add_argument(
        "--source", type=Path, help="Read an existing raw dataset and model snapshot"
    )
    modes = prepare.add_mutually_exclusive_group()
    modes.add_argument("--data-only", action="store_true")
    modes.add_argument("--training", action="store_true")
    train = commands.add_parser(
        "train", parents=[live], help="Train a language-side LoRA adapter"
    )
    train.add_argument("--variant", choices=("fixed", "shuffled"), default="fixed")
    train.add_argument(
        "--config", type=Path, default=Path("configs/training/lora.yaml")
    )
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--resume", action="store_true")
    evaluate = commands.add_parser(
        "evaluate", parents=[live], help="Generate and score fresh responses"
    )
    evaluate.add_argument("--adapter", type=Path)
    evaluate.add_argument(
        "--suite", choices=("main", "swap", "validation"), default="main"
    )
    evaluate.add_argument("--smoke", action="store_true")
    evaluate.add_argument("--output", type=Path)
    photo = commands.add_parser(
        "transfer",
        parents=[live],
        help="Run the locked photo protocol with local adapters",
    )
    photo.add_argument(
        "--adapters", type=Path, help="Parent directory of fixed/ and shuffled/"
    )
    photo.add_argument("--output", type=Path)
    photo.add_argument(
        "--historical", action="store_true", help="Require the original adapter hashes"
    )
    return p


def replay_settings(path: Path) -> dict[str, int]:
    config = yaml.safe_load(path.read_text())
    if (
        not isinstance(config, dict)
        or config.keys() != {"seed", "draws"}
        or any(type(v) is not int for v in config.values())
        or not (1 <= config["draws"] <= 100_000 and config["seed"] >= 0)
    ):
        raise ValueError("Expected an integer seed >= 0 and 1 to 100000 draws")
    return config


def execute(command: str, args: Record) -> Record:
    if command == "smoke":
        from .evaluation.archive import load
        from .inference.questions import swap_options
        from .statistics import GroupedBootstrap

        questions, trials = load(Path("."))
        for q in questions[:5]:
            if swap_options(swap_options(q["question"])) != q["question"]:
                raise ValueError("Option swap did not round trip")
        scores = [
            [
                int(
                    trials["main", "direct", False, q["id"], 4542].prediction
                    == q["answer"]
                )
            ]
            for q in questions[:5]
        ]
        interval = GroupedBootstrap([[i] for i in range(5)], draws=50).estimate(scores)
        return {
            "source": "recorded",
            "trials_verified": len(trials),
            "sample_size": len(scores),
            "sample_correct": round(interval.estimate * len(scores)),
        }
    if command == "reproduce":
        from .evaluation import reproduce
        from .photo_report import replay_photos

        cfg = replay_settings(args["config"])
        figures = not args["no_figures"]
        tables = reproduce(figures=figures, draws=cfg["draws"], seed=cfg["seed"])
        stats: Record = {
            "spinbench": [
                row for row in tables["robustness"] if row["view"] == "direct"
            ],
            "seeds": [4542, 5542, 6542],
            "results": "results/summary.json",
            "sha256": digest(Path("results/summary.json")),
        }
        stats["whatsup"] = replay_photos(figures=figures)
        return stats
    if command == "prepare":
        from .data import prepare

        return prepare(**args)
    if command == "train":
        from .training import train

        return train(**args)
    if command == "evaluate":
        from .inference import evaluate

        return evaluate(**args)
    if command == "transfer":
        from .photo_report import export_photos, replay_photos
        from .transfer import run_transfer

        root = args["root"]
        adapters = args["adapters"] or root / "adapters"
        out = args["output"] or root / "transfer"
        metrics = run_transfer(root, adapters, out, historical=args["historical"])
        export_photos(root, out, out / "recorded")
        metrics["summary"] = replay_photos(
            out / "recorded", out / "results", figures=False
        )
        return metrics
    raise ValueError("Unknown command")


def main(argv: list[str] | None = None) -> int:
    args = vars(parser().parse_args(argv))
    command = args.pop("command")
    logging.basicConfig(format="%(levelname)s %(message)s", level=logging.INFO)
    try:
        if command in ("serve", "demo"):
            import uvicorn

            from .serving import create_app

            if not 1 <= args["port"] <= 65535:
                raise ValueError("Port must be in 1..65535")
            uvicorn.run(create_app(), host="127.0.0.1", port=args["port"])
            return 0
        if command in ("history", "compare"):
            if command == "compare" and len(args["ids"]) < 2:
                raise ValueError("Provide at least two run IDs")
            print(json.dumps(history(Path("runs"), **args), indent=2))
            return 0
        params = dict(args)
        if command == "transfer":
            from .transfer import CONFIG

            params["config"] = CONFIG
        with experiment(command, params) as summary:
            summary.update(execute(command, args))
        print(json.dumps(summary, indent=2))
        return 0
    except (ValueError, RuntimeError, OSError, ImportError, yaml.YAMLError) as exc:
        print(f"vlm-spatial: {exc}", file=sys.stderr)
        return 1
