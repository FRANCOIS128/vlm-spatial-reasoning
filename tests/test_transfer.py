"""CPU checks for the photograph protocol, exported calls and paired analysis."""

import json
import shutil
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from vlm_spatial import photo_report, transfer
from vlm_spatial.data.io import Record, digest, rows, write
from vlm_spatial.photo_report import (
    ARCHIVE,
    analyze_photos,
    consistent,
    load_photos,
    replay_photos,
)
from vlm_spatial.transfer import MODELS, VIEWS, Photo, protocol, select


@pytest.mark.parametrize("slot", range(4))
def test_selection_uses_the_gold_caption(slot: int) -> None:
    options = ["A toy to the left of a table"] * 4
    options[slot] = "A ball of yarn to the right of a chair"
    file = "ball-of-yarn_right_of_chair.jpeg"
    row = {
        "filename": "controlled_images/" + file,
        "gold_index": slot,
        "caption_options": options,
    }
    assert select([row]) == [Photo(file, "ball of yarn", "chair", "B")]
    options[slot] = "A toy on a table"
    assert select([row]) == []
    options[slot] = "A toy to the left of a table"
    with pytest.raises(ValueError, match="disagree"):
        select([row])
    with pytest.raises(ValueError, match="gold_index"):
        select([{**row, "gold_index": True}])


def test_interventions_change_one_prompt_feature() -> None:
    example = Photo("ball_left_of_chair.jpeg", "ball", "chair", "A")
    paraphrase = protocol()["paraphrase"]
    prompts = {v: example.question(v, paraphrase) for v in VIEWS}
    original = prompts["original"]
    assert "is ball on the left or right of chair" in original
    assert prompts["mirror"] == original
    assert prompts["swap"] == original.replace("A. left, B. right", "A. right, B. left")
    assert "is chair on the left or right of ball" in prompts["reverse"]
    assert prompts["paraphrase"].startswith(
        "Looking at the photo, which side of the chair is the ball on?"
    )
    assert [example.label(v) for v in VIEWS] == list("ABBBA")
    for view, letter in zip(VIEWS, "ABBBA", strict=True):
        assert consistent("A", letter, view)
        assert not consistent("B", letter, view)
        assert not consistent(None, letter, view)
        assert not consistent(letter, None, view)
    with pytest.raises(ValueError, match="intervention"):
        example.question("unexpected", paraphrase)


def test_generation_mirrors_pixels_once_and_excludes_warmup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise the real dispatch loop with an asymmetric fixture and no MLX dependency.
    image = Image.new("L", (768, 384))
    image.paste(255, (384, 0, 768, 384))
    photo = Photo("ball_left_of_chair.jpeg", "ball", "chair", "A")
    (tmp_path / "whatsup").mkdir()
    image.save(tmp_path / "whatsup" / photo.file)
    for model in MODELS[1:]:
        (tmp_path / model).mkdir()
        for file in ("adapter_config.json", "adapters.safetensors"):
            (tmp_path / model / file).write_bytes(b"fixture")
    stub = MagicMock(
        load_seconds=0.1, parameters=100, adapter_parameters=0, adapter_bytes=0
    )
    stub.predict.return_value = {
        "answer": "A",
        "raw": "A",
        "seed": 4542,
        "prepare_s": 0.1,
        "generate_s": 0.2,
        "parse_s": 0.0,
        "seconds": 0.3,
        "peak_gb": 1.0,
        "generated_tokens": 2,
    }
    monkeypatch.setattr(transfer, "MLXModel", lambda *args: stub)
    monkeypatch.setattr(transfer, "version", lambda package: "fixture")
    monkeypatch.setattr(transfer, "photos", lambda cache, cfg: [photo])
    out = tmp_path / "run"
    assert transfer.run_transfer(tmp_path, tmp_path, out)["calls"] == 15
    assert stub.predict.call_count == 18
    calls = stub.predict.call_args_list[1:6]
    for view, call in zip(VIEWS, calls, strict=True):
        pixels, prompt = call.args
        assert pixels.mode == "RGB" and pixels.size == (384, 192)
        assert pixels.getpixel((0, 0)) == ((255,) * 3 if view == "mirror" else (0,) * 3)
        assert prompt == photo.question(view, protocol()["paraphrase"])
        assert call.kwargs == {"seed": 4542, "greedy": True, "max_tokens": 8}
    transfer.run_transfer(tmp_path, tmp_path, out)
    assert stub.predict.call_count == 18
    monkeypatch.setattr(photo_report, "photos", lambda cache, cfg: [photo])
    export = tmp_path / "export"
    photo_report.export_photos(tmp_path, out, export)
    records = rows(export / "responses.jsonl")
    assert len(records) == 15 and all("raw" not in r for r in records)
    first = out / "frozen/000.json"
    item = json.loads(first.read_bytes())
    item["calls"]["mirror"]["raw"] = "B"
    write(first, item)
    with pytest.raises(ValueError, match="prediction"):
        photo_report.export_photos(tmp_path, out, export)
    (tmp_path / "fixed/adapter_config.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity changed"):
        transfer.run_transfer(tmp_path, tmp_path, out)


def test_matched_photo_grid_and_shared_errors() -> None:
    cohort, trials, session = load_photos(ARCHIVE)
    assert session["identity"]["adapters"] == protocol()["historical_adapters"]
    assert len(cohort) == len({p.file for p in cohort}) == 206
    assert len({p.target for p in cohort}) == 58
    assert len({p.reference for p in cohort}) == 3
    pairs = Counter((p.target, p.reference) for p in cohort)
    assert len(pairs) == 103 and set(pairs.values()) == {2}
    assert set(trials) == set(product(MODELS, range(206), VIEWS))
    for i, p in enumerate(cohort):
        for view in VIEWS:
            answer = trials["fixed", i, view]["answer"]
            assert answer == trials["shuffled", i, view]["answer"]
            # Keep scoring against the locked labels even for this disputed pair.
            assert (answer != p.label(view)) == (
                (p.target, p.reference) == ("pillow", "chair")
            )
        assert trials["frozen", i, "reverse"]["answer"] == "A"


def test_rebuild_public_results_and_figure(tmp_path: Path) -> None:
    out = tmp_path / "results"
    primary = replay_photos(ARCHIVE, out)
    assert [(r["successes"], r["n"]) for r in primary] == [
        (202, 206),
        (204, 206),
        (204, 206),
    ]
    for name in (
        "transfer.json",
        "transfer.csv",
        "transfer_paired.csv",
        "efficiency.csv",
    ):
        assert (out / name).read_bytes() == (Path("results") / name).read_bytes()
    with Image.open(tmp_path / "assets/transfer.png") as figure:
        assert figure.width > figure.height > 600
        figure.verify()


def test_secondary_endpoints_and_timing() -> None:
    tables = analyze_photos(ARCHIVE)
    scores = {(r["model"], r["metric"]): r for r in tables["transfer"]}
    assert [scores["frozen", v]["successes"] for v in VIEWS] == [
        202,
        204,
        201,
        103,
        203,
    ]
    assert [scores["frozen", v]["letter_B"] for v in VIEWS] == [101, 103, 100, 0, 102]
    assert [scores["frozen", v + "_consistency"]["successes"] for v in VIEWS[1:]] == [
        204,
        201,
        101,
        205,
    ]
    for m in MODELS:
        assert all(scores[m, v]["invalid"] == 0 for v in VIEWS)
        assert scores[m, "both_placements"]["n"] == 103
        assert scores[m, "both_placements"]["successes"] == (
            100 if m == "frozen" else 102
        )
        assert scores[m, "all_five"]["successes"] == (100 if m == "frozen" else 204)
    for row in tables["efficiency"]:
        assert (row["loads"], row["calls"]) == (1, 1030)
        assert row["adapter_parameters"] == (
            0 if row["model"] == "frozen" else 8_409_600
        )
        assert row["parameters"] == 2_213_241_664 + row["adapter_parameters"]
        assert row["mean_s"] == pytest.approx(
            sum(row[f"mean_{k}"] for k in photo_report.MEASURES[:3])
        )
        assert 0 < row["p50_s"] <= row["p95_s"]
        assert row["calls_per_s"] == pytest.approx(1 / row["mean_s"])
        assert row["tokens_per_s"] == pytest.approx(2 / row["mean_s"])


def test_paired_intervals_resample_nouns_and_weight_photos() -> None:
    cohort, trials, _ = load_photos(ARCHIVE)
    # Reconstruct the primary contrast directly from letter pairs and variable cluster sizes.
    effects: dict[str, list[int]] = {}
    for i, p in enumerate(cohort):
        expected = "AB" if p.gold == "A" else "BA"
        correct = {
            m: "".join(trials[m, i, v]["answer"] for v in ("original", "swap"))
            == expected
            for m in ("fixed", "frozen")
        }
        effects.setdefault(p.target, []).append(correct["fixed"] - correct["frozen"])
    draws = np.random.default_rng(4542).choice(58, size=(10_000, 58))
    sizes = np.array([len(cluster) for cluster in effects.values()])
    sums = np.array([sum(cluster) for cluster in effects.values()])
    differences = 100 * sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    expected_ci = np.quantile(differences, [0.025, 0.975])
    paired = analyze_photos(ARCHIVE)["transfer_paired"]
    assert len(paired) == 36
    for row in paired:
        assert (row["groups"], row["draws"], row["seed"]) == (58, 10_000, 4542)
        if row["second"] == "fixed":
            assert row["difference_pp"] == row["low_pp"] == row["high_pp"] == 0
        elif row["metric"] == "both_orders":
            assert row["difference_pp"] == pytest.approx(200 / 206)
            assert [row["low_pp"], row["high_pp"]] == pytest.approx(expected_ci)
        elif row["metric"] == "reverse":
            assert row["difference_pp"] == pytest.approx(100 * 101 / 206)
            assert row["low_pp"] > 46 and row["high_pp"] == 50


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    return shutil.copytree(ARCHIVE, tmp_path / "archive")


def replace_data(folder: Path, filename: str, value: Record | list[Record]) -> None:
    write(folder / filename, value)
    manifest = json.loads((folder / "sha256.json").read_bytes())
    manifest[filename] = digest(folder / filename)
    write(folder / "sha256.json", manifest)


def test_null_answers_are_failures_without_removing_photos(archive: Path) -> None:
    calls = rows(archive / "responses.jsonl")
    for r in calls:
        if (r["model"], r["photo"], r["view"]) == ("fixed", 0, "original"):
            r["answer"] = None
    replace_data(archive, "responses.jsonl", calls)
    scores = {
        r["metric"]: r
        for r in analyze_photos(archive)["transfer"]
        if r["model"] == "fixed"
    }
    assert scores["original"]["invalid"] == 1
    assert scores["original"]["n"] == 206
    assert scores["both_orders"]["successes"] == scores["all_five"]["successes"] == 203
    assert scores["both_placements"]["successes"] == 101
    assert scores["swap"]["successes"] == 204
    assert all(scores[v + "_consistency"]["successes"] == 205 for v in VIEWS[1:])


@pytest.mark.parametrize("name", ["responses.jsonl", "session.json", "cohort.jsonl"])
def test_checksum_mismatch(archive: Path, name: str) -> None:
    with (archive / name).open("ab") as fp:
        fp.write(b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_photos(archive)


@pytest.mark.parametrize(
    "error", ["missing", "duplicate", "answer", "photo", "seconds", "peak_gb"]
)
def test_rejects_bad_trials_even_after_rehashing(archive: Path, error: str) -> None:
    data = rows(archive / "responses.jsonl")
    if error == "missing":
        data.pop()
    elif error == "duplicate":
        data[0] = data[1]
    else:
        data[0][error] = {"answer": "C", "photo": False, "seconds": 1, "peak_gb": 0}[
            error
        ]
    replace_data(archive, "responses.jsonl", data)
    with pytest.raises(ValueError, match="photo"):
        load_photos(archive)


def test_rejects_changed_identity_and_gold(archive: Path) -> None:
    data = rows(archive / "cohort.jsonl")
    data[0]["gold"], data[1]["gold"] = data[1]["gold"], data[0]["gold"]
    replace_data(archive, "cohort.jsonl", data)
    with pytest.raises(ValueError, match="labels"):
        load_photos(archive)
    session = json.loads((archive / "session.json").read_bytes())
    session["identity"]["protocol"] = "0" * 64
    replace_data(archive, "session.json", session)
    with pytest.raises(ValueError, match="identity"):
        load_photos(archive)
