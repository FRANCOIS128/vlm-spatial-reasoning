"""Integration checks for offline scheduling and fault-tolerant live jobs."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image

from vlm_spatial.data import synthetic
from vlm_spatial.data.io import checked_examples, rows, write
from vlm_spatial.inference import relation_question
from vlm_spatial.inference import runner as run
from vlm_spatial.inference.questions import flip, swap_options
from vlm_spatial.training import _datasets


def test_synthetic_builder_end_to_end(tmp_path, monkeypatch):
    # Synthetic unit fixture only. Neither MLX nor a real image archive is required.
    data = tmp_path / "data"
    data.mkdir()
    records = []
    with ZipFile(tmp_path / "scene.zip", "w") as archive:
        for i in range(8):
            image = f"images/{i}.png"
            with archive.open(image, "w") as f:
                Image.new("RGB", (150, 75), (0, i, 90)).save(f, format="PNG")
            records.append(
                {
                    "images": [image],
                    "metadata": {
                        "task_type": min(synthetic.SOURCE_TASKS),
                        "objectA": "cup",
                        "objectB": "ball",
                        "centerA": [i, 20],
                        "centerB": [100 + i, 50],
                    },
                }
            )

        def locations(*args):
            return [{"target": [0, 1, 35, 45], "reference": [100, 5, 120, 20]}] * 8

        monkeypatch.setattr(synthetic, "_locations", locations)
        stats = synthetic.build(tmp_path, archive, records, None)
    assert stats["retained"] == 8 and stats["validation_pairs"] == 1
    write(data / "manifest.json", {"synthetic": stats})
    folder = data / "train"
    sets = []
    for split in ("train", "validation"):
        fixed = checked_examples(folder, "fixed", split)
        shuffled = checked_examples(folder, "shuffled", split)
        ids = {r["meta"]["pair"] for r in fixed}
        sets.append(ids)
        assert len(fixed) == len(ids) * 24
        for a, b in zip(fixed, shuffled, strict=True):
            assert a["images"] == b["images"] and a["meta"]["id"] == b["meta"]["id"]
            assert not a["meta"]["options_swapped"]
            expected = a["messages"][1]["content"]
            label = a["messages"][2]["content"]
            if b["meta"]["options_swapped"]:
                expected, label = swap_options(expected), flip(label)
            assert b["messages"][1]["content"] == expected
            assert b["messages"][2]["content"] == label
    assert not sets[0].intersection(sets[1])
    assert _datasets(folder, "fixed", tmp_path / "staging", True) == (2, 2)
    assert len(run.plan(data, "validation", False)[1]) == 24
    (folder / fixed[0]["images"][0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_examples(folder, "fixed", "validation")


@pytest.mark.parametrize(("suite", "expected"), [("main", 2700), ("swap", 1800)])
def test_reconstruct_schedule(monkeypatch, suite, expected):
    archive = json.loads(Path("data/recorded/mapping.json").read_bytes())
    samples = [
        {"id": s["source_id"], "image": s["image_path"], "question": s["question"]}
        for s in archive
    ]
    monkeypatch.setattr(run, "load_inputs", lambda *args: samples)
    _, jobs = run.plan(Path("."), suite, False)
    assert len(jobs) == len({job.key for job in jobs}) == expected
    n = expected // 300
    assert jobs[n].view == jobs[1].view and jobs[n].seed == jobs[0].seed + 1
    assert jobs[expected // 3].seed == jobs[0].seed + 1000
    assert all(not hasattr(job, "answer") for job in jobs)


def test_resume_and_tamper_detection(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    Image.new("RGB", (64, 32)).save(data / "sample.png")
    q = {"id": "1", "image": "sample.png", "question": relation_question("toy", "jar")}
    labels = data / "labels/answers.jsonl"
    write(labels, [{"id": "1", "answer": "A"}])
    monkeypatch.setattr(run, "LABEL_HASH", run.digest(labels))
    monkeypatch.setattr(run, "load_inputs", lambda *args: [q])
    monkeypatch.setattr(run, "verify_model", lambda path: None)
    monkeypatch.setattr(run, "version", lambda x: "fixture")
    calls = []

    class Fixture:
        load_seconds = parameters = adapter_parameters = adapter_bytes = 0

        def __init__(self, *args):
            pass

        def locate(self, *args):
            calls.append("locate")
            return {"target": None, "reference": None}

        def predict(self, image, text, crop, seed=4542, **opts):
            if not opts["greedy"]:
                calls.append("predict")
                if calls.count("predict") == 3:
                    raise InterruptedError
            answer = "B" if "A. right" in text else "A"
            return {"answer": answer, "raw": answer, "seed": seed, "seconds": 1}

    monkeypatch.setattr(run, "MLXModel", Fixture)
    out = tmp_path / "out"

    def evaluate():
        return run.evaluate(tmp_path, suite="swap", smoke=True, output=out)

    with pytest.raises(InterruptedError):
        evaluate()
    assert len(list((out / "jobs").glob("*.json"))) == 2
    assert not (out / "summary.json").exists()
    result = evaluate()
    assert result["metrics"]["direct_swap"]["consistency"] == 1
    assert len(rows(out / "predictions.jsonl")) == 6
    assert all("correct" not in row for row in rows(out / "predictions.jsonl"))
    assert evaluate() == result
    assert calls.count("locate") == 1 and calls.count("predict") == 7
    artifact = next((out / "jobs").glob("*.json"))
    value = json.loads(artifact.read_bytes())
    value["result"]["seconds"] += 1
    write(artifact, value)
    with pytest.raises(ValueError, match="Invalid cached job"):
        evaluate()
    with pytest.raises(ValueError, match="different runs"):
        run.evaluate(tmp_path, suite="main", smoke=True, output=out)


def test_retry_uses_only_remaining_steps_and_revalidates_final_files(
    tmp_path, monkeypatch
):
    from vlm_spatial import training

    monkeypatch.setattr(training.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(training.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(training, "verify_model", lambda *args: None)
    monkeypatch.setattr(training, "version", lambda *args: "test")
    monkeypatch.setattr(training, "_datasets", lambda *args: (2, 2))
    write(tmp_path / "data/train/checksums.json", {})
    calls = []

    def fake_fit(root, attempt, settings, count, val_n, steps, previous, smoke):
        calls.append((steps, previous))
        header = json.dumps({"w": {"shape": [1, 2], "data_offsets": [0, 8]}}).encode()
        body = len(header).to_bytes(8, "little") + header + bytes(8)
        write(attempt / "adapter_config.json", {})
        if previous is None:
            (attempt / "0000001_adapters.safetensors").write_bytes(body)
            raise InterruptedError
        (attempt / "adapters.safetensors").write_bytes(body)
        return {}

    monkeypatch.setattr(training, "_fit", fake_fit)
    with pytest.raises(InterruptedError):
        training.train(tmp_path, smoke=True)
    with pytest.raises(ValueError, match="resume"):
        training.train(tmp_path, smoke=True)
    summary = training.train(tmp_path, smoke=True, resume=True)
    adapter = tmp_path / "smoke/adapters/fixed"
    assert calls == [
        (2, None),
        (1, adapter / "attempt-001/0000001_adapters.safetensors"),
    ]
    assert summary["restart"] == "weights only"
    assert (
        summary["starting_step"],
        summary["steps_completed"],
        summary["steps_remaining"],
    ) == (1, 2, 0)
    start = json.loads((adapter / "attempt-002/start.json").read_bytes())
    assert (start["steps_completed"], start["steps_remaining"]) == (1, 1)
    assert training.train(tmp_path, smoke=True) == summary
    assert len(calls) == 2
    (adapter / "adapters.safetensors").write_bytes(b"altered")
    with pytest.raises(ValueError, match="SHA-256"):
        training.train(tmp_path, smoke=True)


def test_localization_cache_is_bound_to_runtime_and_prompt(tmp_path, monkeypatch):
    calls = []

    class Localizer:
        def __init__(self, model):
            pass

        def locate(self, image, target, reference, seed):
            calls.append((target, reference, seed))
            return {"target": [0, 0, 20, 20], "reference": [30, 10, 60, 40]}

    monkeypatch.setattr(synthetic, "version", lambda name: "runtime-1")
    monkeypatch.setattr(synthetic, "MLXModel", Localizer)
    pair = synthetic.Pair("a.png", "sha", "cup", "ball", (10, 10), (80, 10))
    with ZipFile(tmp_path / "images.zip", "w") as archive:
        with archive.open(pair.image, "w") as f:
            Image.new("RGB", (100, 60)).save(f, format="PNG")

        def locate():
            return synthetic._locations(tmp_path, [pair], archive, None)

        result = locate()
        assert locate() == result and len(calls) == 1
        monkeypatch.setattr(synthetic, "version", lambda name: "runtime-2")
        assert locate() == result and len(calls) == 2
        original = synthetic.engine.LOCATE
        monkeypatch.setattr(synthetic.engine, "LOCATE", "new prompt")
        assert locate() == result and len(calls) == 3
        monkeypatch.setattr(synthetic.engine, "LOCATE", original)
        assert locate() == result and len(calls) == 3


def test_recorded_boxes_verify_raw_source_without_local_runtime(tmp_path, monkeypatch):
    snapshot = tmp_path / "source"
    path = snapshot / "data/train/localization.jsonl"
    write(path, [{"raw_output": "{}"}])
    monkeypatch.setattr(synthetic, "HISTORICAL_LOCALIZATION", run.digest(path))
    directory = tmp_path / "local"
    revision = synthetic.HISTORICAL_REVISION
    assert synthetic._recorded(directory, snapshot, revision) == rows(path)
    assert synthetic._recorded(directory, None, revision) == rows(path)
    assert synthetic._recorded(directory, None, "different") == []
    monkeypatch.setattr(synthetic.engine, "LOCATE", "changed prompt")
    assert synthetic._recorded(directory, None, revision) == []
    with pytest.raises(ValueError, match="original model and prompt"):
        synthetic._recorded(directory, snapshot, revision)
