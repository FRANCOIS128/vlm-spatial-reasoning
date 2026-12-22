"""Shared option-order scoring, recorded lookups and serialized MLX inference."""

import asyncio
import base64
import binascii
import gc
import importlib.util
import io
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException
from PIL import Image, ImageOps

from vlm_spatial.data.io import pins

from .schemas import (
    MAX_BYTES,
    MODELS,
    Example,
    Letter,
    Live,
    Model,
    Prediction,
    Recorded,
    Result,
    Status,
    View,
)

MODEL_ERRORS = (
    RuntimeError,
    ValueError,
    ImportError,
    OSError,
    TypeError,
    KeyError,
    MemoryError,
)

if TYPE_CHECKING:
    from vlm_spatial.inference import MLXModel


def score(
    model: Model,
    swapped: bool,
    prediction: Letter | None,
    seconds: float,
    answer: Letter | None,
    choices: tuple[str, str],
) -> Prediction:
    """Compare the chosen option index in the original order, never the raw letters."""
    index = None if prediction is None else int((prediction == "B") != swapped)
    return Prediction(
        model=model,
        swapped=swapped,
        prediction=prediction,
        seconds=seconds,
        content=choices[index] if index is not None else None,
        correct=None if answer is None else index == int(answer == "B"),
    )


def consistency(predictions: list[Prediction]) -> dict[Model, bool] | None:
    if len({p.swapped for p in predictions}) < 2:
        return None
    pairs = {(p.model, p.swapped): p.prediction for p in predictions}
    return {
        model: {pairs[model, False], pairs[model, True]} == {"A", "B"}
        for model in dict.fromkeys(p.model for p in predictions)
    }


def replay(
    row: dict[str, Any],
    sample: Recorded,
    models: tuple[Model, ...],
    orders: tuple[bool, ...],
) -> Result:
    trials = {
        (t["model"], t["swapped"]): t
        for t in row["trials"]
        if t["view"] == sample.view and t["seed"] == sample.seed
    }
    choices = (
        ("left", "right")
        if row["type"] == "relation"
        else (row["target"], row["reference"])
    )
    predictions = []
    for model in models:
        for swapped in orders:
            trial = trials.get((model, swapped))
            if trial is None:
                raise HTTPException(404, "No recorded trial for this selection.")
            predictions.append(
                score(
                    model,
                    swapped,
                    trial["prediction"],
                    trial["call_s"],
                    row["answer"],
                    choices,
                )
            )
    return Result(
        mode="recorded",
        view=sample.view,
        seed=sample.seed,
        id=row["id"],
        question=row["question"].replace("<image>", "").strip().splitlines()[0],
        choices=choices,
        answer=row["answer"],
        target=row["target"],
        reference=row["reference"],
        size=row["size"],
        boxes=row["boxes"],
        crops=row["crops"],
        localization_s=row["localization_s"],
        predictions=predictions,
        consistent=consistency(predictions),
    )


def example(row: dict[str, Any], view: View, seed: int) -> Example:
    result = replay(
        row,
        Recorded(mode="recorded", id=row["id"], seed=seed, view=view),
        MODELS,
        (False, True),
    )
    assert result.consistent is not None
    return Example(
        id=row["id"],
        source_id=row["source_id"],
        target=row["target"],
        reference=row["reference"],
        changed=not result.consistent["frozen"],
        both_correct={
            m: all(p.correct for p in result.predictions if p.model == m)
            for m in MODELS
        },
        consistent=result.consistent,
    )


def decode_image(encoded: str) -> Image.Image:
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise HTTPException(422, "Invalid base64 image.") from None
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 5 MiB.")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > 4_000_000 or max(source.size) > 4096:
                raise HTTPException(
                    413, "Use up to 4 megapixels and 4096 pixels per side."
                )
            if getattr(source, "is_animated", False):
                raise HTTPException(415, "Use a single still image.")
            return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(415, "Use a valid JPEG or PNG image.") from None


class LiveEngine:
    """Cache one model on one MLX thread. Never queue multiple users' images."""

    def __init__(self, root: Path):
        base = root / ".local"
        self.model_dir = Path(os.environ.get("VLM_MODEL", base / "model"))
        self.adapters = {
            key: Path(os.environ.get(f"VLM_{key.upper()}", base / "adapters" / key))
            for key in ("fixed", "shuffled")
        }
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.slot = BoundedSemaphore(1)
        self.loaded: tuple[Model, MLXModel] | None = None
        self.failed: set[Model] = set()

    def status(self, model: Model) -> Status:
        reason = None
        if platform.system() != "Darwin" or platform.machine() != "arm64":
            reason = "Live inference requires Apple Silicon."
        elif importlib.util.find_spec("mlx_vlm") is None:
            reason = "Install the MLX-VLM dependencies for live inference."
        elif not all(
            (self.model_dir / name).is_file() for name in pins()["model"]["files"]
        ):
            reason = "Set VLM_MODEL to the local Qwen3.5-2B checkpoint."
        elif model != "frozen" and not all(
            (self.adapters[model] / name).is_file()
            for name in ("adapter_config.json", "adapters.safetensors")
        ):
            reason = f"Set VLM_{model.upper()} to the local {model} adapter."
        elif model in self.failed or "frozen" in self.failed:
            reason = "Model loading failed. Verify local files and restart the server."
        return Status(available=reason is None, reason=reason)

    def _load(self, name: Model) -> "MLXModel":
        if self.loaded is None or self.loaded[0] != name:
            self.loaded = None
            gc.collect()
            try:
                from vlm_spatial.inference import MLXModel

                self.loaded = name, MLXModel(self.model_dir, self.adapters.get(name))
            except MODEL_ERRORS:
                self.failed.add(name)
                raise HTTPException(
                    503, "Could not load the local model or adapter."
                ) from None
        return self.loaded[1]

    def _run(
        self, sample: Live, models: tuple[Model, ...], orders: tuple[bool, ...]
    ) -> Result:
        image = decode_image(sample.image)
        for name in ("frozen", *models):
            status = self.status(name)
            if not status.available:
                raise HTTPException(503, status.reason)

        from vlm_spatial.grounding import rectangles, render
        from vlm_spatial.inference import relation_question, swap_options
        from vlm_spatial.inference.questions import SUFFIX

        prompt = relation_question(sample.target, sample.reference)
        if sample.question:
            prompt = f"{sample.question}\n A. left, B. right\n{SUFFIX}"
        location = self._load("frozen").locate(
            image, sample.target, sample.reference, seed=sample.seed
        )
        boxes = {key: location[key] for key in ("target", "reference")}
        rects = rectangles(boxes, image.size)
        auxiliary = (
            None if sample.view == "direct" else render(image, rects[sample.view])
        )
        predictions = []
        choices = ("left", "right")
        for model in models:
            for swapped in orders:
                trial = self._load(model).predict(
                    image,
                    swap_options(prompt) if swapped else prompt,
                    auxiliary=auxiliary,
                    max_tokens=8,
                    seed=sample.seed,
                )
                predictions.append(
                    score(
                        model,
                        swapped,
                        trial["answer"],
                        trial["seconds"],
                        sample.answer,
                        choices,
                    )
                )
        return Result(
            mode="live",
            view=sample.view,
            seed=sample.seed,
            target=sample.target,
            reference=sample.reference,
            question=prompt.replace("<image>", "").strip().splitlines()[0],
            choices=choices,
            answer=sample.answer,
            size=image.size,
            boxes=boxes,
            localization_s=location["seconds"],
            crops={key: rects[key] for key in ("target", "pair")},
            predictions=predictions,
            consistent=consistency(predictions),
        )

    async def infer(
        self, sample: Live, models: tuple[Model, ...], orders: tuple[bool, ...]
    ) -> Result:
        if not self.slot.acquire(blocking=False):
            raise HTTPException(
                429, "A live request is already running.", headers={"Retry-After": "5"}
            )
        # Client disconnects must not free the slot until the MLX worker finishes.
        try:
            job = self.executor.submit(self._run, sample, models, orders)
            job.add_done_callback(lambda _: self.slot.release())
            return await asyncio.wrap_future(job)
        except HTTPException:
            raise
        except MODEL_ERRORS:
            raise HTTPException(
                503, "Live inference failed. Check model files and memory."
            ) from None

    def close(self) -> None:
        self.executor.shutdown(wait=True)
