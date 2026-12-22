"""Integrity checks shared by the asset loader, training and inference."""

import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import yaml

LOCK = Path("configs/models/qwen.yaml")
Record = dict[str, Any]


def pins() -> Record:
    specs = yaml.safe_load(LOCK.read_text(encoding="utf-8"))
    if not isinstance(specs, dict) or set(specs) != {"model", "dataset"}:
        raise ValueError("Expected model and dataset specifications")
    for name in ("model", "dataset"):
        spec = specs[name]
        if (
            not isinstance(spec, dict)
            or set(spec) != {"id", "revision", "files"}
            or not isinstance(spec["id"], str)
            or not isinstance(spec["revision"], str)
            or not isinstance(spec["files"], dict)
            or not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", spec["id"])
            or not re.fullmatch("[a-f0-9]{40}", spec["revision"])
            or not spec["files"]
            or any(
                not isinstance(file, str)
                or not isinstance(checksum, str)
                or not re.fullmatch(r"[\w][\w.-]*", file)
                or not re.fullmatch("[a-f0-9]{64}", checksum)
                for file, checksum in spec["files"].items()
            )
        ):
            raise ValueError(f"Invalid asset specification for {name}")
    return specs


def digest(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


@lru_cache(maxsize=256)
def _checked_digest(path: Path, identity: tuple[int, ...]) -> str:
    # Verify multi-GB weights once per file version in this process.
    return digest(path)


def verify(path: Path, checksum: str) -> None:
    stat = path.stat()
    key = stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    if _checked_digest(path.resolve(), key) != checksum:
        raise ValueError(f"SHA-256 mismatch for {path}")


def verify_model(folder: Path) -> None:
    files = pins()["model"]["files"]
    if not any(f.endswith(".safetensors") for f in files):
        raise ValueError("Missing model weights in asset specification")
    for name, sha in files.items():
        verify(folder / name, sha)
    if any(path.name not in files for path in folder.glob("*.safetensors")):
        raise ValueError("Unexpected model weights in checkpoint directory")


def rows(path: Path) -> list[Record]:
    with path.open(encoding="utf-8") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def write(path: Path, value: Any) -> None:
    """Atomically publish JSON or JSONL after flushing to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as fp:
        for row in value if path.suffix == ".jsonl" else [value]:
            json.dump(row, fp, ensure_ascii=False, allow_nan=False)
            fp.write("\n")
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(fp.name, path)


@contextmanager
def exclusive(folder: Path) -> Iterator[None]:
    """Hold a process lock while mutating local MLX state."""
    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as fp:
        try:
            fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another job is using {folder}") from exc
        yield


def checked_examples(folder: Path, variant: str, split: str) -> list[Record]:
    """Validate the selected training or validation records and all referenced assets."""
    manifest = json.loads((folder.parent / "manifest.json").read_bytes())
    checksums = folder / "checksums.json"
    verify(checksums, manifest["synthetic"]["checksums"])
    hashes = json.loads(checksums.read_bytes())
    name = f"{variant}/{split}.jsonl"
    verify(folder / name, hashes[name])
    examples = rows(folder / name)
    if not examples or len(examples) != manifest["synthetic"]["counts"][name]:
        raise ValueError("Incomplete synthetic split")
    for file in {path for row in examples for path in row["images"]}:
        if Path(file).parent != Path("images"):
            raise ValueError("Unexpected synthetic image path")
        verify(folder / file, hashes[file])
    return examples


def fingerprint(obj: Record) -> str:
    """Canonical digest for local JSON records and run specifications."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def cache(path: Path, key: str, record: Record | None = None) -> Record:
    """Bind an inference result to its exact input and check it on every read."""
    if record is not None:
        payload: Record = {"key": key, "result": record}
        write(path, {**payload, "sha256": fingerprint(payload)})
        return record
    payload = json.loads(path.read_bytes())
    if (
        not isinstance(payload, dict)
        or payload.pop("sha256", None) != fingerprint(payload)
        or payload.get("key") != key
        or not isinstance(payload.get("result"), dict)
    ):
        raise ValueError(f"Invalid cached job: {path.name}")
    return payload["result"]
