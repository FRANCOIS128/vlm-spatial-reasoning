import csv
import json
from pathlib import Path

import pytest

from vlm_spatial.cli import main, parser, replay_settings
from vlm_spatial.tracking import experiment, history


def test_replay_configuration():
    assert replay_settings(Path("configs/evaluation/replay.yaml")) == {
        "seed": 4542,
        "draws": 10000,
    }
    assert parser().parse_args(["train"]).variant == "fixed"


@pytest.mark.parametrize(
    "text",
    ["seed: true\ndraws: 10", "seed: 1\ndraws: 0", "seed: 1\ndraws: 3\ntest: 1", "[]"],
)
def test_reject_bad_settings(tmp_path, text):
    file = tmp_path / "settings.yaml"
    file.write_text(text)
    with pytest.raises(ValueError):
        replay_settings(file)


def test_history_and_exports(tmp_path):
    with experiment("smoke", {"seed": 5}, tmp_path) as metrics:
        metrics["accuracy"] = 0.75
    with pytest.raises(RuntimeError), experiment("smoke", {}, tmp_path):
        raise RuntimeError("Runtime unavailable")
    with pytest.raises(KeyboardInterrupt), experiment("smoke", {}, tmp_path):
        raise KeyboardInterrupt
    table = history(tmp_path, [], tmp_path / "history.json")
    full = json.loads((tmp_path / "history.json").read_bytes())
    assert {r["status"] for r in table} == {"completed", "failed", "interrupted"}
    assert len({r["id"] for r in table}) == 3
    assert all(
        r["elapsed_s"] > 0 and r["hardware"] and r["archive_sha256"] for r in full
    )
    ok = next(r for r in full if r["status"] == "completed")
    assert ok["settings"]["seed"] == 5
    assert ok["metrics"]["accuracy"] == 0.75
    selection = [table[1]["id"], table[0]["id"]]
    history(tmp_path, selection, tmp_path / "compare.csv")
    with (tmp_path / "compare.csv").open() as fp:
        assert [row["id"] for row in csv.DictReader(fp)] == selection
    with pytest.raises(ValueError):
        history(tmp_path, ["../"])


def test_cli_validation(capsys):
    assert main(["compare", "one"]) == 1
    assert "two" in capsys.readouterr().err
    assert main(["demo", "--port", "0"]) == 1


def test_smoke_records_checked_grid(tmp_path, monkeypatch, capsys):
    from vlm_spatial import cli

    monkeypatch.setattr(
        cli, "experiment", lambda command, params: experiment(command, params, tmp_path)
    )
    assert main(["smoke"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["trials_verified"] == 11700
    assert history(tmp_path, [])[0]["metrics"] == report
