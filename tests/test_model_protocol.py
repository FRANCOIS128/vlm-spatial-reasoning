"""CPU contract tests for inference, geometry, and training safeguards."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml
from PIL import Image

from vlm_spatial.data.io import digest, pins, verify, write
from vlm_spatial.data.spinbench import HELD, components, fetch, load_inputs, separate
from vlm_spatial.data.synthetic import (
    SOURCE_TASKS,
    Pair,
    candidates,
    mirror_box,
    questions,
    validation_indices,
)
from vlm_spatial.grounding import pixel_boxes, rectangles, render
from vlm_spatial.inference import MLXModel, relation_question, swap_options
from vlm_spatial.inference.engine import tensor_count
from vlm_spatial.inference.questions import flip, names, parse_answer
from vlm_spatial.training import DEFAULT_CONFIG, LoRA, checkpoint


def test_asset_import_rejects_changed_snapshot(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    f = source / "asset"
    f.write_bytes(b"approved")
    spec = {"id": "org/repo", "revision": "local", "files": {"asset": digest(f)}}
    cache = tmp_path / "cache"
    fetch(spec, cache, source, True)
    verify(cache / "asset", digest(f))
    (cache / "asset").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(spec, cache, source, True)
    assert len(pins()["model"]["revision"]) == 40


def test_transitive_split_keys():
    assert components([["a"], ["b"], ["c"], ["a", "b"], ["c", "d"]]) == [
        [0, 1, 3],
        [2, 4],
    ]
    with pytest.raises(ValueError, match="leakage"):
        separate({"a"}, {"b"}, {"a"})


def test_altered_manifest_with_privileged_labels_fails(tmp_path):
    write(
        tmp_path / "splits/eval.jsonl",
        [{"image": "x", "id": "1", "question": "q", "answer": "A"}],
    )
    with pytest.raises(ValueError, match="SHA-256"):
        load_inputs(tmp_path, "eval")


def test_forbid_training_overlaps_and_nonseparated_centres(tmp_path):
    source = min(SOURCE_TASKS)
    examples = []
    with ZipFile(tmp_path / "images.zip", "w") as archive:
        for i, (pixels, xa, xb) in enumerate(
            [
                (1, 10, 105),  # held-out
                (1, 14, 112),  # renamed identical image
                (3, 10, 91),  # same named object centre
                (4, 21, 72),  # gap below threshold
                (5, 21, 74),  # threshold included
                (5, 21, 74),  # duplicate source pair
            ]
        ):
            name = f"images/{i}.png"
            archive.writestr(name, bytes([pixels]))
            examples.append(
                {
                    "images": [name],
                    "metadata": {
                        "task_type": source if i else HELD,
                        "objectA": "a",
                        "objectB": "b",
                        "centerA": [xa, 0],
                        "centerB": [xb, 0],
                    },
                }
            )
        assert [p.image for p in candidates(archive, examples)] == ["images/4.png"]


def test_preserve_shared_image_or_named_center():
    pairs = [Pair("f", str(i), "cup", "box", (i, 10), (120 + i, 20)) for i in range(12)]
    pairs.extend(
        [
            Pair("f", "0", "cup", "box", (53, 4), (155, 44)),
            Pair("g", "z", "book", "box", (0, 7), (155, 44)),
        ]
    )
    validation = validation_indices(pairs)
    assert 0 < len(validation) < len(pairs)
    assert (0 in validation) == (12 in validation) == (13 in validation)
    assert validation_indices(pairs) == validation


def test_mirror_relabels_all_templates_and_boxes():
    pair = Pair("f", "xy", "tea_cup", "ball", (10, 4), (94, 10))
    original = list(questions(pair, False))
    assert [r[2] for r in original] == ["A", "B", "A", "B"]
    for (_, q, a), (_, r, b) in zip(original, questions(pair, True), strict=True):
        assert q == r and b == flip(a)
        assert names(q) in [("tea cup", "ball"), ("ball", "tea cup")]
        assert q != swap_options(q) and swap_options(swap_options(q)) == q
    assert mirror_box((10, 5, 40, 25), 100) == [60, 5, 90, 25]


def test_swap_guards_malformed_input():
    with pytest.raises(ValueError):
        swap_options("A or B?")
    q = relation_question("cat", "dog")
    assert "A. right, B. left" in swap_options(q)
    with pytest.raises(ValueError):
        swap_options(q + "\n" + q)


@pytest.mark.parametrize(
    ("raw", "thinking", "expected"),
    [
        ("A", False, "A"),
        (" B.\n<|im_end|>", False, "B"),
        ("B<|endoftext|>", False, "B"),
        ("A because", False, None),
        ("A or B", False, None),
        ("b", False, None),
        ("B", True, None),
        ("A</think> B", True, "B"),
        ("<think>A", False, None),
        ("<think>B</think>A", False, "A"),
        ("B</think>A or B", True, None),
    ],
)
def test_answer_contract(raw, thinking, expected):
    assert parse_answer(raw, thinking) == expected


@pytest.mark.parametrize(
    "bad",
    [
        [0, 1, 3, 0],
        [-1, 0, 20, 30],
        [0, 0, 1001, 1],
        [0, 0, True, 1],
        [0, 0, 2],
        [0, 0, float("nan"), 1],
    ],
)
def test_reject_invalid_localization(bad):
    with pytest.raises(ValueError):
        pixel_boxes(json.dumps({"target": bad, "reference": None}), (300, 40))


def test_geometry_and_canvas():
    pred = '~~~json [{"target":[50,200,250,600], "reference":[700,300,1000,800]}] ~~~'
    boxes = pixel_boxes(pred, (200, 100))
    assert boxes["target"] == [10, 20, 50, 60]
    frames = rectangles(boxes, (200, 100))
    assert frames["target"] == (6, 16, 54, 64)
    assert frames["target_shift"] == (36, 16, 84, 64)
    assert frames["expanded"] == (0, 0, 78, 88)
    x, y, u, v = frames["pair"]
    a, b, c, d = frames["area_matched"]
    assert (u - x, v - y) == (c - a, d - b)
    image = Image.new("RGB", (200, 100), "navy")
    padded = render(image, frames["duplicate"])
    assert padded.size == (256, 256) and padded.getpixel((5, 0)) == (255, 255, 255)
    assert padded.getpixel((100, 100)) == (0, 0, 128)


def test_truncated_localizer_falls_back(monkeypatch):
    def truncated(*args):
        return {
            "raw": '{"target":[1,2,3,4],"reference":[1,2,3,4]}',
            "finish_reason": "length",
            "prepare_s": 0,
            "generate_s": 0,
        }

    monkeypatch.setattr(MLXModel, "_generate", truncated)
    image = Image.new("RGB", (200, 100))
    loc = object.__new__(MLXModel).locate(image, "cup", "ball")
    assert loc["error"] and loc["target"] is None
    assert set(rectangles(loc, image.size).values()) == {(0, 0, 200, 100)}


def test_lora_defaults_and_high_rate_warning(tmp_path, caplog):
    cfg = LoRA.read(DEFAULT_CONFIG)
    assert (cfg.rank, cfg.alpha, cfg.epochs, cfg.learning_rate) == (8, 16.0, 2, 1e-5)
    custom = tmp_path / "config.yaml"
    values = yaml.safe_load(DEFAULT_CONFIG.read_text())
    custom.write_text(yaml.safe_dump({**values, "learning_rate": 1e-4}))
    LoRA.read(custom)
    assert "swap control" in caplog.text
    for change in (
        {"rank": False},
        {"learning_rate": float("nan")},
        {"epochs": 0},
        {"train_vision": True},
        {"dropout": 1},
        {"alpha": 0},
        {"save_every": -1},
    ):
        custom.write_text(yaml.safe_dump({**values, **change}))
        with pytest.raises(ValueError):
            LoRA.read(custom)


def test_resume_ignores_partial_tensor(tmp_path: Path):
    folder = tmp_path / "attempt-001"
    write(folder / "start.json", {"steps_completed": 4})
    write(folder / "adapter_config.json", {})
    header = json.dumps({"w": {"shape": [1, 2], "data_offsets": [0, 8]}}).encode()
    body = len(header).to_bytes(8, "little") + header + bytes(8)
    first = folder / "0000002_adapters.safetensors"
    first.write_bytes(body)
    (folder / "0000004_adapters.safetensors").write_bytes(body[:-1])
    assert tensor_count(first) == 2
    assert checkpoint(tmp_path, 10) == (first, 6)
