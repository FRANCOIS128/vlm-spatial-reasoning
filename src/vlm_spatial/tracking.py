"""Small, local run ledger. Keep private execution metadata outside release artifacts."""

import csv
import json
import platform
import re
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from uuid import uuid4

import yaml

from .data.io import Record, digest, pins, write


def git_version() -> Record:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def environment() -> Record:
    versions = {}
    for package in (
        "vlm-spatial-reasoning",
        "numpy",
        "Pillow",
        "matplotlib",
        "PyYAML",
        "mlx",
        "mlx-vlm",
        "transformers",
        "torch",
    ):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    hardware = {
        "os": platform.system(),
        "release": platform.release(),
        "arch": platform.machine(),
        "cpu": platform.processor(),
    }
    if platform.system() == "Darwin":
        try:
            hardware["cpu"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return {
        "hardware": hardware,
        "python": sys.version.split()[0],
        "packages": versions,
    }


def describe(args: Record) -> Record:
    settings: Record = {
        k: str(v) if isinstance(v, Path) else v for k, v in args.items()
    }
    config = args.get("config")
    if config is not None and Path(config).is_file():
        settings["yaml"] = yaml.safe_load(Path(config).read_text())
        settings["config_sha256"] = digest(Path(config))
    adapter = args.get("adapter")
    if adapter:
        weights = Path(adapter) / "adapters.safetensors"
        if weights.is_file():
            settings["adapter_sha256"] = digest(weights)
    return settings


@contextmanager
def experiment(
    command: str, args: Record, ledger: Path = Path("runs")
) -> Iterator[Record]:
    """Record errors and interrupts even when no new predictions were written."""
    now = datetime.now(UTC)
    uid = f"{now:%Y%m%dT%H%M%SZ}-{command}-{uuid4().hex[:8]}"
    path = ledger / uid / "run.json"
    start = time.perf_counter()
    summary: Record = {}
    run: Record = {
        "id": uid,
        "command": command,
        "start": now.isoformat(),
        "status": "running",
        "git": git_version(),
        **environment(),
        "metrics": summary,
    }
    write(path, run)
    try:
        spec = pins()
        run.update(
            model_revision=spec["model"]["revision"],
            dataset_revision=spec["dataset"]["revision"],
            settings=describe(args),
        )
        if command == "transfer":
            run["dataset_revision"] = run["settings"]["yaml"]["revision"]
        if command in ("reproduce", "smoke"):
            run["archive_sha256"] = digest(Path("data/recorded/sha256.json"))
        write(path, run)
        yield summary
        run["status"] = "completed"
    except BaseException as exc:
        run["status"] = (
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        )
        run["error"] = {"type": type(exc).__name__, "message": str(exc)[:800]}
        raise
    finally:
        run["elapsed_s"] = time.perf_counter() - start
        write(path, run)


def history(ledger: Path, ids: list[str], export: Path | None = None) -> list[Record]:
    """Project selected runs to a common table, keeping nested metrics in JSON."""
    if any(not re.fullmatch(r"[a-zA-Z0-9-]+", i) for i in ids):
        raise ValueError("Invalid experiment ID")
    paths = (
        [ledger / i / "run.json" for i in ids]
        if ids
        else sorted(ledger.glob("*/run.json"))
    )
    records = [json.loads(p.read_bytes()) for p in paths]
    table = []
    for row in records:
        compact = {
            k: row.get(k)
            for k in (
                "id",
                "status",
                "command",
                "elapsed_s",
                "model_revision",
                "dataset_revision",
            )
        }
        compact["commit"] = row["git"]["commit"]
        compact["metrics"] = row["metrics"]
        table.append(compact)
    if export is not None:
        if export.suffix == ".json":
            write(export, records)
        elif export.suffix == ".csv" and table:
            export.parent.mkdir(parents=True, exist_ok=True)
            with export.open("w", encoding="utf8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                for run in table:
                    writer.writerow(
                        {**run, "metrics": json.dumps(run["metrics"], sort_keys=True)}
                    )
        else:
            raise ValueError("Choose a .json or .csv output and at least one run")
    return table
