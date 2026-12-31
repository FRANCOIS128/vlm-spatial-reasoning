"""Regression, corruption and statistical checks for CPU replay."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vlm_spatial.evaluation import recorded, reproduce
from vlm_spatial.evaluation.analysis import Tables, reverse_pairs
from vlm_spatial.evaluation.archive import SEEDS, Trial, load, load_trials, verify
from vlm_spatial.statistics import GroupedBootstrap, components

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/recorded"


@pytest.fixture(scope="module")
def replay(tmp_path_factory: pytest.TempPathFactory) -> Tables:
    # Leave the checkout untouched. Rebuild all tables from the minimal release data.
    sandbox = tmp_path_factory.mktemp("replay")
    shutil.copytree(SOURCE, sandbox / "data/recorded")
    tables = reproduce(sandbox, figures=False)
    assert json.loads((sandbox / "results/summary.json").read_text()) == tables
    assert (sandbox / "results/summary.json").read_bytes() == (
        ROOT / "results/summary.json"
    ).read_bytes()
    for key, rows in tables.items():
        output = sandbox / f"results/{key}.csv"
        assert output.read_bytes() == (ROOT / "results" / output.name).read_bytes()
        with output.open(newline="") as stream:
            assert len(list(csv.DictReader(stream))) == len(rows)
    return tables


def test_frozen_baselines(replay: Tables) -> None:
    rows = {r["view"]: r for r in replay["main"]}
    assert len(rows) == 9 and sum(r["n"] for r in rows.values()) == 2700
    assert [rows[name]["correct"] for name in ("direct", "thinking", "pair")] == [
        236,
        273,
        212,
    ]
    assert [rows["direct"][f"correct_{seed}"] for seed in SEEDS] == [82, 75, 79]
    assert rows["thinking"]["invalid"] == 14
    assert rows["thinking"]["accuracy"] == 273 / 300
    assert rows["pair"]["answer_s"] == pytest.approx(0.56024953)
    assert rows["pair"]["serial_s"] == pytest.approx(3.496716)
    assert rows["direct"]["serial_s"] == rows["direct"]["answer_s"]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("frozen", (236, 179, 124, 133)),
        ("fixed", (285, 285, 285, 300)),
        ("shuffled", (282, 285, 282, 297)),
        ("fixed_lr1e-4", (180, 118, 7, 16)),
        ("shuffled_lr1e-4", (179, 122, 1, 1)),
    ],
)
def test_order_effects(replay: Tables, model: str, expected: tuple[int, ...]) -> None:
    direct = next(
        r for r in replay["robustness"] if r["model"] == model and r["view"] == "direct"
    )
    metrics = ["accuracy", "swapped_accuracy", "both_orders", "consistency"]
    assert [direct[m] * direct["n"] for m in metrics] == pytest.approx(expected)
    assert direct["consistent_wrong"] == expected[3] - expected[2]
    assert direct["original_only"] == expected[0] - expected[2]
    assert direct["swapped_only"] == expected[1] - expected[2]
    assert direct["neither_correct"] == direct["consistent_wrong"]


def test_repeated_frozen_controls_are_separate_sessions() -> None:
    items, index = load(ROOT)
    matched = []
    for q in items:
        for seed in SEEDS:
            for view in ("direct", "pair"):
                a = index["main", view, False, q["id"], seed]
                b = index["frozen", view, False, q["id"], seed]
                matched.append(a.prediction == b.prediction)
    assert len(matched) == 600 and all(matched)


def test_category_bias_insensitive_to_pixels_in_these_trials(replay: Tables) -> None:
    relations = {
        (r["model"], r["view"]): r
        for r in replay["swap_by_type"]
        if r["type"] == "relation"
    }
    pair = relations["frozen", "pair"]
    assert pair["original_B"] == pair["swapped_B"] == pair["n"] == 180
    assert pair["consistency"] == 0
    assert pair["original_gold_B"] == 123 and pair["swapped_gold_B"] == 57
    assert relations["frozen", "duplicate"]["original_B"] == 178
    assert relations["fixed", "direct"]["swapped_B"] == 60


def test_wrong_can_be_consistent(replay: Tables) -> None:
    wrong = [r for r in replay["cases"] if r["fixed_both"] == 0]
    assert len(wrong) == 5 and len({r["image"] for r in wrong}) == 3
    assert all(r["fixed_consistent"] == 3 for r in wrong)
    assert sum(r["shuffled_correct"] for r in wrong) == 3


def test_coverage_and_missing_boxes(replay: Tables) -> None:
    by_view = {r["view"]: r for r in replay["coverage"]}
    assert all(r["fallbacks"] == 1 for r in by_view.values())
    assert (
        by_view["pair"]["mean_area_fraction"]
        == by_view["area_matched"]["mean_area_fraction"]
    )
    assert by_view["pair"]["full_predicted_reference"] == 99
    assert by_view["area_matched"]["full_predicted_reference"] == 27


def test_reverse_consistency_differs_from_accuracy(replay: Tables) -> None:
    rows = {r["arm"]: r for r in replay["reverse"]}
    assert rows["main.direct"]["pairs"] == 14 and rows["main.direct"]["n"] == 42
    assert rows["main.direct"]["opposite_answers"] == 25
    assert rows["main.direct"]["both_correct"] == 23
    assert rows["main.thinking"]["both_correct"] == 36
    assert rows["main.pair"]["both_correct"] == 0
    assert rows["fixed.direct"]["both_correct"] == 39
    details = replay["reverse_trials"]
    assert len(details) == 42 * len(rows)
    assert all(d["first_gold"] != d["second_gold"] for d in details)
    assert sum(d["both_correct"] for d in details if d["arm"] == "fixed.direct") == 39


def test_reverse_requires_matched_image_and_roles() -> None:
    q = {"type": "relation", "image_id": "i", "target": "cup", "reference": "pen"}
    reverse = {**q, "target": "pen", "reference": "cup"}
    assert reverse_pairs([q, reverse]) == [(0, 1)]
    assert reverse_pairs([q, {**reverse, "image_id": "j"}]) == []
    assert reverse_pairs([q, {**reverse, "type": "object_choice"}]) == []


def test_data_and_adapter_provenance(replay: Tables) -> None:
    for run in replay["training"]:
        assert run["rank"] == 8 and run["alpha"] == 16
        assert run["train_rows"] == 24 * run["train_pairs"] == 528
        assert run["validation_rows"] == 24 * run["validation_pairs"] == 96
        assert run["trainable_params"] == 8_409_600
        assert run["trainer_total_params"] == 2_213_241_088
    checks = {(r["model"], r["split"]): r for r in replay["synthetic_checks"]}
    assert checks["shuffled_lr1e-4", "train"]["predicted_B"] == 528
    assert checks["fixed_lr1e-4", "train"]["predicted_B"] == 173
    assert (
        checks["fixed", "validation"]["correct"]
        == checks["shuffled", "validation"]["correct"]
        == 95
    )


def test_transitive_grouping_across_two_shared_keys() -> None:
    assert components([("1_1", "x"), ("1_2", "y"), ("2_1", "y"), ("3_1", "z")]) == [
        [0, 1, 2],
        [3],
    ]


def test_question_weighting_and_repeated_seeds() -> None:
    bootstrap = GroupedBootstrap([[0, 1], [2]])
    single = np.array([[1], [1], [-1]])
    scores = bootstrap.estimate(single)
    assert scores.estimate == pytest.approx(1 / 3)
    assert (scores.low, scores.high) == (-1, 1)
    assert scores == bootstrap.estimate(single.repeat(3, axis=1))
    assert bootstrap.paired(single, single).low == 0


@pytest.mark.parametrize("groups", [[], [[]], [[0, 0]], [[0], [2]]])
def test_malformed_partitions(groups: list[list[int]]) -> None:
    with pytest.raises(ValueError, match="partition"):
        GroupedBootstrap(groups)


def test_bootstrap_requires_matched_finite_trials() -> None:
    estimator = GroupedBootstrap([[0], [1]])
    with pytest.raises(ValueError, match="Unmatched"):
        estimator.paired([[0], [1]], [[1]])
    with pytest.raises(ValueError, match="complete"):
        estimator.estimate([[1], [float("nan")]])


@pytest.mark.parametrize(
    ("first", "second", "result"),
    [
        ("main.pair", "main.area_matched", (1.0, -0.666667, 3.436426)),
        ("fixed.direct", "frozen.direct", (16.333333, 9.427609, 22.442244)),
        ("fixed.direct.both", "frozen.direct.both", (53.666667, 45.214521, 62.136344)),
        (
            "fixed.direct.consistent",
            "frozen.direct.consistent",
            (55.666667, 47.115385, 64.261782),
        ),
        ("shuffled.direct", "fixed.direct", (-1.0, -3.092784, 0.0)),
    ],
)
def test_paired_differences(
    replay: Tables, first: str, second: str, result: tuple[float, ...]
) -> None:
    row = next(
        r for r in replay["paired"] if r["first"] == first and r["second"] == second
    )
    assert (row["groups"], row["draws"], row["seed"]) == (54, 10_000, 4542)
    assert [row[k] for k in ("difference_pp", "low_pp", "high_pp")] == pytest.approx(
        result, abs=1e-6
    )


def test_wrong_order_and_invalid_answer() -> None:
    trial = Trial("fixed", "direct", True, "q", 1, "A", 0.1, 2, 5.1)
    assert trial.content == "B"
    invalid = Trial("main", "thinking", False, "q", 1, None, 1, 2048, 5.1)
    assert invalid.content is None


@pytest.mark.parametrize(
    "filename", ["labels.json", "predictions.csv", "images/i001.png"]
)
def test_changed_file_detected(tmp_path: Path, filename: str) -> None:
    folder = tmp_path / "recorded"
    shutil.copytree(SOURCE, folder)
    (folder / filename).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(folder)


def test_duplicate_cannot_mask_missing_trial(tmp_path: Path) -> None:
    path = tmp_path / "partial.csv"
    header, first = (
        (SOURCE / "predictions.csv").read_text().splitlines(keepends=True)[:2]
    )
    path.write_text(header + first)
    with pytest.raises(ValueError, match="Missing"):
        load_trials(path, ["q001"])
    path.write_text(header + first + first)
    with pytest.raises(ValueError, match="Duplicate"):
        load_trials(path, ["q001"])


def test_recorded_viewer_uses_followup_sessions() -> None:
    items = recorded(ROOT)
    assert len(items) == 100 and len({q["image_id"] for q in items}) == 54
    assert all(len(q["trials"]) == 90 for q in items)
    for q in items:
        with Image.open(ROOT / q["image_path"]) as im:
            assert list(im.size) == q["size"]
