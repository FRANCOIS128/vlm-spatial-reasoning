"""CPU integration tests for the local browser and model API."""

import asyncio
import base64
import io
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from PIL import Image

from vlm_spatial.serving import create_app
from vlm_spatial.serving.engine import LiveEngine, consistency, score
from vlm_spatial.serving.schemas import MAX_B64, Live, Status

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = {"mode": "recorded", "id": "q012"}


def call(path: str, data: Any = None, **kwargs: Any) -> httpx.Response:
    async def request() -> httpx.Response:
        app = create_app(ROOT)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
            ) as client,
        ):
            if data is None and "content" not in kwargs:
                return await client.get(path, **kwargs)
            return await client.post(path, json=data, **kwargs)

    return asyncio.run(request())


def as_b64(fmt: str = "PNG", size: tuple[int, int] = (40, 40)) -> str:
    stream = io.BytesIO()
    Image.new("RGB", size).save(stream, fmt)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def test_startup_and_schema() -> None:
    health = call("/health").json()
    assert health["recorded"] and health["examples"] == 100
    assert call("/models").json()["recorded"] == ["frozen", "fixed", "shuffled"]
    paths = call("/openapi.json").json()["paths"]
    assert {"/predict", "/compare", "/evaluate/swap"} <= paths.keys()
    assert "Recorded results" in call("/").text
    assert call("/static/app.js").status_code == 200


def test_demo_uses_real_outcomes_and_images() -> None:
    rows = call("/examples?view=direct&seed=4542").json()
    assert len(rows) == 100
    item = next(row for row in rows if row["id"] == "q012")
    assert item["changed"] and item["both_correct"]["fixed"]
    for crop, width in [("original", 200), ("target", 256), ("pair", 256)]:
        response = call("/examples/q012/image?crop=" + crop)
        assert response.headers["content-type"] == "image/png"
        with Image.open(io.BytesIO(response.content)) as image:
            assert image.size == (width, width)


def test_compare_single_and_swapped_predictions() -> None:
    swap = call("/evaluate/swap", {"sample": SAMPLE}).json()
    assert swap["mode"] == "recorded"
    assert swap["consistent"] == {"frozen": False, "fixed": True, "shuffled": True}
    assert len(swap["predictions"]) == 6
    original, switched = swap["predictions"][:2]
    assert original["prediction"] == switched["prediction"] == "B"
    assert original["content"] == "right" and original["correct"]
    assert switched["content"] == "left" and not switched["correct"]
    assert call("/predict", {"sample": SAMPLE}).json()["predictions"] == [original]
    compared = call("/compare", {"sample": SAMPLE, "swapped": True}).json()
    assert compared["predictions"] == swap["predictions"][1::2]
    assert compared["consistent"] is None


def test_object_choice_swap() -> None:
    result = call(
        "/evaluate/swap",
        {
            "sample": {**SAMPLE, "id": "q004", "seed": 5542, "view": "pair"},
            "models": ["fixed"],
        },
    ).json()
    assert result["choices"] == [result["target"], result["reference"]]
    for trial in result["predictions"]:
        index = int(trial["prediction"] == "B") ^ int(trial["swapped"])
        assert result["choices"][index] == trial["content"]


def test_consistency_and_correctness_are_distinct() -> None:
    first = score("frozen", False, "B", 0.2, "A", ("left", "right"))
    second = score("frozen", True, "A", 0.2, "A", ("left", "right"))
    assert not first.correct and not second.correct
    assert consistency([first, second]) == {"frozen": True}
    invalid = score("frozen", True, None, 0.2, None, ("left", "right"))
    assert invalid.correct is None and invalid.content is None
    assert consistency([first, invalid]) == {"frozen": False}


@pytest.mark.parametrize(
    ("extra", "code"),
    [
        ({"id": "q999"}, 404),
        ({"seed": 1}, 404),
        ({"view": "other"}, 422),
        ({"seed": True}, 422),
        ({"answer": "A"}, 422),
        ({"id": "../x"}, 422),
        ({"mode": "anything"}, 422),
    ],
)
def test_invalid_lookup(extra: dict[str, Any], code: int) -> None:
    assert call("/predict", {"sample": {**SAMPLE, **extra}}).status_code == code


def test_bad_request_and_size_limits() -> None:
    assert (
        call("/compare", {"sample": SAMPLE, "models": ["fixed", "fixed"]}).status_code
        == 422
    )
    assert (
        call(
            "/predict", content=b"{}", headers={"content-type": "text/plain"}
        ).status_code
        == 415
    )
    assert call("/predict", content=b"x" * (MAX_B64 + 8193)).status_code == 413
    assert (
        call(
            "/predict", content=b"{}", headers={"transfer-encoding": "chunked"}
        ).status_code
        == 411
    )


@pytest.mark.parametrize(
    ("encoded", "code"),
    [
        ("not base64", 422),
        (as_b64("GIF"), 415),
        (as_b64("PNG", (4097, 32)), 413),
        (as_b64("JPEG", (2048, 2048)), 413),
    ],
)
def test_bad_upload(encoded: str, code: int) -> None:
    response = call(
        "/predict",
        {
            "sample": {
                "mode": "live",
                "image": encoded,
                "target": "cup",
                "reference": "pen",
            }
        },
    )
    assert response.status_code == code
    assert encoded not in response.text


def test_missing_checkpoint_is_not_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VLM_MODEL", str(tmp_path))
    assert not call("/health").json()["live"]
    response = call(
        "/predict",
        {
            "sample": {
                "mode": "live",
                "image": as_b64(),
                "target": "cup",
                "reference": "pen",
            }
        },
    )
    assert response.status_code == 503
    assert "predictions" not in response.json()


def test_busy_device_returns_429() -> None:
    engine = LiveEngine(ROOT)
    sample = Live(mode="live", image=as_b64(), target="cup", reference="pen")
    assert engine.slot.acquire(blocking=False)
    with pytest.raises(HTTPException) as error:
        asyncio.run(engine.infer(sample, ("frozen",), (False,)))
    assert error.value.status_code == 429
    engine.close()


def test_live_dispatch_with_test_double(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []
    loads: list[Path] = []

    class Device:
        def __init__(self, folder: Path, adapter: Path | None):
            loads.append(folder)
            assert adapter is None

        def locate(
            self, image: Image.Image, target: str, reference: str, seed: int
        ) -> dict[str, Any]:
            assert image.size == (40, 40) and (target, reference, seed) == (
                "cup",
                "pen",
                4542,
            )
            return {
                "target": [2, 4, 6, 8],
                "reference": [14, 16, 18, 20],
                "seconds": 0.2,
            }

        def predict(
            self,
            image: Image.Image,
            prompt: str,
            auxiliary: Image.Image,
            seed: int,
            max_tokens: int,
        ) -> dict[str, Any]:
            assert auxiliary.size == (256, 256) and max_tokens == 8
            prompts.append(prompt)
            return {"answer": "A", "seconds": 0.3}

    monkeypatch.setattr(LiveEngine, "status", lambda *args: Status(available=True))
    monkeypatch.setattr("vlm_spatial.inference.MLXModel", Device)
    sample = {
        "mode": "live",
        "image": as_b64(),
        "target": "cup",
        "reference": "pen",
        "view": "pair",
        "question": "Which side is the cup on?",
    }
    response = call("/evaluate/swap", {"sample": sample, "models": ["frozen"]})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    result = response.json()
    assert result["mode"] == "live" and result["id"] is None
    assert all(item["correct"] is None for item in result["predictions"])
    assert len(loads) == 1 and len(prompts) == 2
    assert "A. left, B. right" in prompts[0] and "A. right, B. left" in prompts[1]


def test_browser_summary_uses_matched_order_pairs() -> None:
    # Check the quantities the chart computes from API responses, including seeds.
    rows = [
        row
        for seed in (4542, 5542, 6542)
        for row in call(f"/examples?seed={seed}").json()
    ]
    assert len(rows) == 300
    assert sum(row["both_correct"]["frozen"] for row in rows) == 124
    assert sum(row["consistent"]["frozen"] for row in rows) == 133
    assert sum(row["both_correct"]["fixed"] for row in rows) == 285
    assert all(row["consistent"]["fixed"] for row in rows)


def test_live_inputs_cannot_add_another_option_line() -> None:
    sample = {
        "mode": "live",
        "image": as_b64(),
        "target": "cup",
        "reference": "bottle",
        "question": "Where is the cup?\n A. left, B. right",
    }
    response = call("/predict", {"sample": sample})
    assert response.status_code == 422
    assert sample["image"] not in response.text


def test_published_figures_are_whitelisted() -> None:
    names = call("/figures").json()
    assert {"accuracy", "latency", "ablation", "failures", "bias", "robustness"} <= set(
        names
    )
    assert "demo" not in names
    assert call("/figures/accuracy").headers["content-type"] == "image/png"
    assert call("/figures/other").status_code == 422
