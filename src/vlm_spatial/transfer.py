"""Generate paired predictions on What'sUp Controlled Images A, with no photo uploads."""

import gc
import json
import logging
import platform
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlopen

import yaml
from PIL import Image, ImageOps

from .data.io import Record, digest, exclusive, pins, verify, write
from .inference import MLXModel, relation_question, swap_options
from .inference.questions import SUFFIX, flip

CONFIG = Path("configs/evaluation/transfer.yaml")
PHOTOS = CONFIG.with_name("photos.json")
MODELS = ("frozen", "fixed", "shuffled")
VIEWS = ("original", "swap", "mirror", "reverse", "paraphrase")
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Photo:
    file: str
    target: str
    reference: str
    gold: str

    def question(self, view: str, paraphrase: str) -> str:
        original = relation_question(self.target, self.reference)
        if view == "reverse":
            return relation_question(self.reference, self.target)
        if view == "swap":
            return swap_options(original)
        if view == "paraphrase":
            prompt = paraphrase.format(reference=self.reference, target=self.target)
            return f"{prompt}\n A. left, B. right\n{SUFFIX}"
        if view not in ("original", "mirror"):
            raise ValueError("Unknown intervention")
        return original

    def label(self, view: str) -> str:
        if view not in VIEWS:
            raise ValueError("Unknown intervention")
        return flip(self.gold) if view in ("swap", "mirror", "reverse") else self.gold


def protocol() -> Record:
    cfg = yaml.safe_load(CONFIG.read_text())
    if (
        cfg["dataset"] != "amitakamath2/whatsup_vlms"
        or not re.fullmatch("[0-9a-f]{40}", cfg["revision"])
        or cfg["model_revision"] != pins()["model"]["revision"]
        or tuple(cfg["conditions"]) != VIEWS
        or not 1 <= cfg["max_side"] <= 1024
        or not 1 <= cfg["max_tokens"] <= 32
    ):
        raise ValueError("Unexpected transfer configuration")
    verify(PHOTOS, cfg["photos_sha256"])
    return cfg


def select(rows: list[Record]) -> list[Photo]:
    """Decode the pinned HF distribution. Its gold caption can occupy any slot."""
    selected = []
    for row in rows:
        index = row["gold_index"]
        if (
            type(index) is not int
            or not 0 <= index < 4
            or len(row["caption_options"]) != 4
        ):
            raise ValueError("Malformed gold_index")
        text = row["caption_options"][index]
        match = re.fullmatch(r"A (.+) to the (left|right) of a (.+)", text)
        if not match:
            if re.search(r"\b(left|right)\b", text):
                raise ValueError("Unrecognized directional caption")
            continue
        target, side, ref = match.groups()
        file = row["filename"].removeprefix("controlled_images/")
        if not re.fullmatch(r"[\w-]+\.jpeg", file) or f"_{side}_of_" not in file:
            raise ValueError("File and caption disagree")
        selected.append(Photo(file, target, ref, "A" if side == "left" else "B"))
    return sorted(selected, key=lambda x: x.file)


def photos(cache: Path, cfg: Record) -> list[Photo]:
    cache.mkdir(parents=True, exist_ok=True)
    base = (
        f"https://huggingface.co/datasets/{cfg['dataset']}/resolve/{cfg['revision']}/"
    )

    def fetch(remote: str, checksum: str) -> None:
        dest = cache / Path(remote).name
        if dest.exists():
            verify(dest, checksum)
            return
        with (
            urlopen(base + remote, timeout=60) as resp,
            NamedTemporaryFile(dir=cache, delete=False) as tmp,
        ):
            tmp.write(resp.read(5_000_000))
        part = Path(tmp.name)
        verify(part, checksum)
        part.replace(dest)

    fetch("test.json", cfg["annotations_sha256"])
    items = select(json.loads((cache / "test.json").read_bytes()))
    manifest = json.loads(PHOTOS.read_bytes())
    groups = Counter((p.target, p.reference, p.gold) for p in items)
    if (
        [p.file for p in items] != [r["file"] for r in manifest]
        or len(items) != 206
        or len({p.target for p in items}) != 58
        or any(groups[p.target, p.reference, flip(p.gold)] != 1 for p in items)
    ):
        raise ValueError("Incomplete photo pairs")
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(
            pool.map(
                lambda r: fetch("controlled_images/" + r["file"], r["sha256"]), manifest
            )
        )
    return items


def run_transfer(
    root: Path, adapters: Path, output: Path, *, historical: bool = False
) -> Record:
    """Cache whole five-view blocks. Resume only with the same code, data and weights."""
    cfg = protocol()
    cache = root / "whatsup"
    items = photos(cache, cfg)
    checksums = {m: digest(adapters / m / "adapters.safetensors") for m in MODELS[1:]}
    if historical and checksums != cfg["historical_adapters"]:
        raise ValueError("Adapters do not match protocol lock")
    code = Path(__file__).parent
    spec = {
        "protocol": digest(CONFIG),
        "data": cfg["revision"],
        "model": cfg["model_revision"],
        "adapters": checksums,
        "adapter_configs": {
            m: digest(adapters / m / "adapter_config.json") for m in checksums
        },
        "code": {
            f: digest(code / f)
            for f in ("transfer.py", "inference/questions.py", "inference/engine.py")
        },
        "runtime": {
            p: version(p) for p in ("mlx", "mlx-vlm", "transformers", "Pillow")
        },
        "platform": [platform.system(), platform.machine(), platform.mac_ver()[0]],
        "seed": cfg["seed"],
    }
    with exclusive(output):
        spec_file = output / "spec.json"
        if spec_file.exists() and json.loads(spec_file.read_bytes()) != spec:
            raise ValueError("Run identity changed. Use another output directory.")
        write(spec_file, spec)
        for name in MODELS:
            folder = output / name
            pending = [
                (i, p)
                for i, p in enumerate(items)
                if not (folder / f"{i:03}.json").exists()
            ]
            if not pending:
                continue
            LOG.info("Loading %s (%d photos remaining)", name, len(pending))
            engine = MLXModel(
                root / "model", None if name == "frozen" else adapters / name
            )
            engine.predict(
                Image.new("RGB", (384, 288), "white"),
                relation_question("ball", "chair"),
                seed=cfg["seed"],
                greedy=True,
                max_tokens=cfg["max_tokens"],
            )
            meta = {
                "load_s": engine.load_seconds,
                "parameters": engine.parameters,
                "adapter_parameters": engine.adapter_parameters,
                "adapter_bytes": engine.adapter_bytes,
            }
            write(folder / f"load-{pending[0][0]:03}.json", meta)
            start = perf_counter()
            for n, (i, photo) in enumerate(pending, 1):
                with Image.open(cache / photo.file) as src:
                    image = src.convert("RGB")
                image.thumbnail((cfg["max_side"],) * 2, Image.Resampling.LANCZOS)
                calls = {}
                for view in VIEWS:
                    pixels = ImageOps.mirror(image) if view == "mirror" else image
                    calls[view] = engine.predict(
                        pixels,
                        photo.question(view, cfg["paraphrase"]),
                        seed=cfg["seed"],
                        max_tokens=cfg["max_tokens"],
                        greedy=True,
                    )
                write(folder / f"{i:03}.json", {"file": photo.file, "calls": calls})
                if n == 1 or n % 10 == 0 or n == len(pending):
                    LOG.info(
                        "%s %d/%d photos, %.2f s/photo",
                        name,
                        n,
                        len(pending),
                        (perf_counter() - start) / n,
                    )
            del engine
            gc.collect()
    return {
        "photos": len(items),
        "calls": len(items) * len(MODELS) * len(VIEWS),
        "output": str(output),
    }
