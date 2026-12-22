"""Local browser and API entry point for archived trials and optional MLX calls."""

import io
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, get_args

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from starlette.middleware.base import RequestResponseEndpoint
from starlette.middleware.trustedhost import TrustedHostMiddleware

from vlm_spatial.evaluation import recorded
from vlm_spatial.grounding import render

from .engine import LiveEngine, example, replay
from .schemas import (
    MAX_B64,
    MODELS,
    Compare,
    Example,
    Health,
    Live,
    Model,
    Models,
    Predict,
    Recorded,
    Result,
    Swap,
    View,
)

STATIC = Path(__file__).parent / "static"
Figure = Literal[
    "robustness", "accuracy", "bias", "latency", "ablation", "failures", "transfer"
]


def create_app(root: Path = Path(".")) -> FastAPI:
    """Run from a checkout. The archive loader verifies the saved files at startup."""
    root = root.resolve()
    index = {row["id"]: row for row in recorded(root)}
    engine = LiveEngine(root)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            engine.close()

    app = FastAPI(title="VLM Spatial Reasoning", lifespan=lifespan)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def limits(request: Request, call_next: RequestResponseEndpoint) -> Response:
        # Require a bounded JSON body before FastAPI parses the base64 field.
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if "transfer-encoding" in request.headers or not length.isdecimal():
                return JSONResponse({"detail": "Content-Length required."}, 411)
            if len(length) > 10 or int(length) > MAX_B64 + 8192:
                return JSONResponse({"detail": "Upload too large."}, 413)
            if (
                request.headers.get("content-type", "").split(";")[0].lower()
                != "application/json"
            ):
                return JSONResponse({"detail": "Send application/json."}, 415)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        if request.method == "POST":
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_input(_: Request, exc: RequestValidationError) -> Response:
        # Omit raw input, especially potentially large private image bytes.
        error = exc.errors()[0]
        return JSONResponse({"detail": error["msg"]}, 422)

    def lookup(qid: str) -> dict[str, Any]:
        if qid not in index:
            raise HTTPException(404, "Unknown recorded question.")
        return index[qid]

    async def run(
        sample: Recorded | Live, models: tuple[Model, ...], orders: tuple[bool, ...]
    ) -> Result:
        if isinstance(sample, Recorded):
            return replay(lookup(sample.id), sample, models, orders)
        return await engine.infer(sample, models, orders)

    @app.get("/", include_in_schema=False)
    def demo() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> Health:
        return Health(
            recorded=bool(index),
            live=engine.status("frozen").available,
            examples=len(index),
        )

    @app.get("/models")
    def models() -> Models:
        """Check local prerequisites without loading any model."""
        return Models(
            recorded=MODELS, live={model: engine.status(model) for model in MODELS}
        )

    @app.get("/examples")
    def examples(
        view: View = "direct", seed: int = Query(4542, ge=0, le=2**31 - 1)
    ) -> list[Example]:
        """Browse individual outcomes for a single saved view and base seed."""
        return [example(row, view, seed) for row in index.values()]

    @app.get("/examples/{qid}/image", response_class=Response)
    def image(
        qid: str, crop: Literal["original", "target", "pair"] = "original"
    ) -> Response:
        row = lookup(qid)
        path = root / row["image_path"]
        if crop == "original":
            return FileResponse(path, media_type="image/png")
        with Image.open(path) as source:
            buf = io.BytesIO()
            render(source, row["crops"][crop]).save(buf, "PNG")
        return Response(buf.getvalue(), media_type="image/png")

    @app.get("/figures")
    def figures() -> list[Figure]:
        return [
            name
            for name in get_args(Figure)
            if (root / "assets" / f"{name}.png").is_file()
        ]

    @app.get("/figures/{name}", response_class=FileResponse)
    def figure(name: Figure) -> FileResponse:
        path = root / "assets" / f"{name}.png"
        if not path.is_file():
            raise HTTPException(404, "Run make reproduce to build the figures.")
        return FileResponse(path, media_type="image/png")

    @app.post("/predict")
    async def predict(request: Predict) -> Result:
        """One model and one option order."""
        return await run(request.sample, (request.model,), (request.swapped,))

    @app.post("/compare")
    async def compare(request: Compare) -> Result:
        """Compare the selected models on the same option order."""
        return await run(request.sample, request.models, (request.swapped,))

    @app.post("/evaluate/swap")
    async def swap(request: Swap) -> Result:
        """Evaluate both orders with shared input, boxes and seed."""
        return await run(request.sample, request.models, (False, True))

    return app
