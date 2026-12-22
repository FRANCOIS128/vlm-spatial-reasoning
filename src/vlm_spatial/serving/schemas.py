"""Request and response contracts for the local spatial reasoning service."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Model = Literal["frozen", "fixed", "shuffled"]
MODELS: tuple[Model, ...] = ("frozen", "fixed", "shuffled")
Letter = Literal["A", "B"]
View = Literal["direct", "pair", "duplicate"]
Mode = Literal["recorded", "live"]
Box = tuple[float, float, float, float]
Rect = tuple[int, int, int, int]
MAX_BYTES = 5 * 1024 * 1024
MAX_B64 = 4 * ((MAX_BYTES + 2) // 3)
Plain = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, pattern=r"^[^<>\x00-\x1f\x7f]+$"
    ),
]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")
    view: View = "direct"
    seed: int = Field(default=4542, strict=True, ge=0, le=2**31 - 1)


class Recorded(Input):
    mode: Literal["recorded"]
    id: str = Field(pattern=r"^q\d{3}$")


class Live(Input):
    mode: Literal["live"]
    image: str = Field(
        min_length=1, max_length=MAX_B64, description="Base64 JPEG or PNG bytes"
    )
    target: Plain = Field(max_length=80)
    reference: Plain = Field(max_length=80)
    question: Plain | None = Field(
        default=None,
        max_length=300,
        description="Left/right question only, without choices",
    )
    answer: Letter | None = Field(
        default=None,
        description="Optional scoring key in the original order (A left, B right)",
    )


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sample: Annotated[Recorded | Live, Field(discriminator="mode")]


class Predict(Request):
    model: Model = "frozen"
    swapped: bool = Field(default=False, strict=True)


class Swap(Request):
    models: tuple[Model, ...] = Field(default=MODELS, min_length=1, max_length=3)

    @field_validator("models")
    @classmethod
    def unique_models(cls, models: tuple[Model, ...]) -> tuple[Model, ...]:
        if len(set(models)) != len(models):
            raise ValueError("Select each model only once")
        return models


class Compare(Swap):
    swapped: bool = Field(default=False, strict=True)


class Prediction(BaseModel):
    model: Model
    swapped: bool
    prediction: Letter | None
    content: str | None
    correct: bool | None
    seconds: float = Field(ge=0, allow_inf_nan=False)


class Result(BaseModel):
    mode: Mode
    view: View
    seed: int
    id: str | None = None
    question: str
    choices: tuple[str, str] = Field(
        description="Original A, B. Swap their positions for swapped trials."
    )
    answer: Letter | None = Field(description="Correct letter in the original order")
    target: str
    reference: str
    size: tuple[int, int]
    boxes: dict[str, Box | None]
    crops: dict[str, Rect]
    localization_s: float | None = None
    predictions: list[Prediction]
    consistent: dict[Model, bool] | None = None


class Example(BaseModel):
    id: str
    source_id: str
    target: str
    reference: str
    changed: bool
    both_correct: dict[Model, bool]
    consistent: dict[Model, bool]


class Status(BaseModel):
    available: bool
    reason: str | None = None


class Health(BaseModel):
    recorded: bool
    live: bool
    examples: int


class Models(BaseModel):
    recorded: tuple[Model, ...]
    live: dict[Model, Status]
