"""One local MLX checkpoint at a time. Imports stay lazy for CPU-only use."""

import json
import math
import platform
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from PIL import Image

from ..data.io import Record, verify_model
from ..grounding import pixel_boxes
from .questions import LOCATE, messages, parse_answer

SAMPLING = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 1.5,
    "presence_context_size": 2048,
}


class VisionModel(Protocol):
    def predict(
        self,
        image: Image.Image,
        question: str,
        auxiliary: Image.Image | None = None,
        seed: int = 4542,
        thinking: bool = False,
        max_tokens: int = 2048,
    ) -> Record: ...

    def locate(
        self, image: Image.Image, target: str, reference: str, seed: int = 4542
    ) -> Record: ...


def tensor_count(path: Path) -> int:
    """Parameter count from tensor shapes, without allocating weights."""
    with path.open("rb") as fp:
        size = int.from_bytes(fp.read(8), "little")
        if not 0 < size < 100_000_000:
            raise ValueError("Invalid safetensors header")
        header = json.loads(fp.read(size))
    return sum(
        math.prod(entry["shape"])
        for key, entry in header.items()
        if key != "__metadata__"
    )


class MLXModel:
    def __init__(self, model_dir: Path, adapter: Path | None = None):
        if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
            raise RuntimeError("Live inference requires Apple Silicon and MLX")
        verify_model(model_dir)
        self.adapter_parameters = self.adapter_bytes = 0
        if adapter is not None:
            weights = adapter / "adapters.safetensors"
            self.adapter_parameters = tensor_count(weights)
            self.adapter_bytes = weights.stat().st_size
            if not (adapter / "adapter_config.json").is_file():
                raise FileNotFoundError("Missing adapter_config.json")
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_vlm import load

        started = perf_counter()
        self.model, self.processor = load(
            str(model_dir.resolve()),
            strict=True,
            trust_remote_code=False,
            adapter_path=str(adapter.resolve()) if adapter else None,
        )
        mx.synchronize()
        self.load_seconds = perf_counter() - started
        tensors = tree_flatten(self.model.parameters())
        self.parameters = sum(v.size for _, v in tensors)
        if self.adapter_parameters != sum(
            v.size for k, v in tensors if k.endswith((".lora_a", ".lora_b"))
        ):
            raise ValueError("Loaded adapter tensor count differs from checkpoint")

    def _generate(
        self,
        text: str | list[dict[str, str]],
        images: list[Image.Image],
        seed: int,
        thinking: bool,
        settings: Record,
    ) -> Record:
        import mlx.core as mx
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import prepare_inputs, should_add_special_tokens

        mx.random.seed(seed)
        mx.reset_peak_memory()
        mx.synchronize()
        started = perf_counter()
        config = self.model.config
        prompt = apply_chat_template(
            self.processor,
            config,
            text,
            num_images=len(images),
            enable_thinking=thinking,
        )
        if not prompt.rstrip().endswith("<think>" if thinking else "</think>"):
            raise ValueError(
                "Chat template does not match the requested reasoning mode"
            )
        # Supply the same tensors as MLX-VLM's dispatch path to time preparation separately.
        inputs: dict[str, Any] = dict(
            prepare_inputs(
                self.processor,
                images=images,
                prompts=prompt,
                image_token_index=getattr(config, "image_token_index", None),
                add_special_tokens=should_add_special_tokens(
                    config.model_type, self.processor
                ),
            )
        )
        inputs["mask"] = inputs.pop("attention_mask", None)
        mx.eval(*[value for value in inputs.values() if isinstance(value, mx.array)])
        mx.synchronize()
        ready = perf_counter()
        try:
            result = generate(
                self.model,
                self.processor,
                prompt,
                enable_thinking=thinking,
                skip_special_tokens=False,
                **inputs,
                **settings,
            )
            mx.synchronize()
            done = perf_counter()
            return {
                "raw": result.text,
                "seed": seed,
                "finish_reason": result.finish_reason,
                "prompt_tokens": result.prompt_tokens,
                "generated_tokens": result.generation_tokens,
                "peak_gb": mx.get_peak_memory() / 1e9,
                "prepare_s": ready - started,
                "generate_s": done - ready,
            }
        finally:
            mx.clear_cache()

    @staticmethod
    def _finish(row: Record, parsing_started: float) -> Record:
        row["parse_s"] = perf_counter() - parsing_started
        row["seconds"] = sum(row[k] for k in ("prepare_s", "generate_s", "parse_s"))
        return row

    def locate(
        self, image: Image.Image, target: str, reference: str, seed: int = 4542
    ) -> Record:
        request = LOCATE.format(target=target, reference=reference)
        row = self._generate(
            request,
            [image],
            seed,
            False,
            {"max_tokens": 256, "temperature": 0.0, "top_p": 1.0},
        )
        started = perf_counter()
        try:
            if row["finish_reason"] == "length":
                raise ValueError("Truncated localizer output")
            row.update(pixel_boxes(row["raw"], image.size), error=None)
        except (TypeError, ValueError) as exc:
            row.update(target=None, reference=None, error=str(exc))
        return self._finish(row, started)

    def predict(
        self,
        image: Image.Image,
        question: str,
        auxiliary: Image.Image | None = None,
        seed: int = 4542,
        thinking: bool = False,
        max_tokens: int = 2048,
        greedy: bool = False,
    ) -> Record:
        views = [image] if auxiliary is None else [image, auxiliary]
        settings = {"temperature": 0.0, "top_p": 1.0} if greedy else SAMPLING
        row = self._generate(
            messages(question, auxiliary is not None),
            views,
            seed,
            thinking,
            {**settings, "max_tokens": max_tokens},
        )
        started = perf_counter()
        row["answer"] = parse_answer(row["raw"], thinking)
        return self._finish(row, started)
