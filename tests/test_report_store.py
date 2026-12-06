"""Season reports in the model store and the local cache."""

import json

import pandas as pd
import pytest

from nba_mcp import report

METRICS = {"full_training_accuracy": 0.6, "validation_accuracy": 0.6, "training_games": 9, "validation_games": 2}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("NBA_MODEL_STORE", str(tmp_path / "models"))
    monkeypatch.setenv("NBA_STATE_DIR", str(tmp_path / "state"))
    return tmp_path


def publish(games=(("0022500001", 1, 0.7), ("0022500002", 0, 0.6))):
    table = report.with_picks(pd.DataFrame(games, columns=["game_id", "home_win", "p_home_network"])
                              .assign(game_date="2025-10-21", p_home_baseline=0.56, home_team="BOS", away_team="DET"))
    return report.save_report(report.build_report(
        season="2025-26", run_id="r", model_version="v", training_cutoff="2025-04-13",
        evaluation_type="held_out", training=METRICS, baseline_training=METRICS, predictions=table), table)


def test_two_artifacts_in_the_store_and_the_cache(store):
    publish()
    for root in (store / "models" / "reports", store / "state" / "reports"):
        folder = root / "2025-26" / "held_out"
        assert sorted(p.name for p in folder.iterdir()) == ["evaluation_predictions.csv", "report.json"]
        saved = json.loads((folder / "report.json").read_text())
        assert saved["predictions"]["file"] == "evaluation_predictions.csv" and saved["predictions"]["games"] == 2
    csv = pd.read_csv(folder / "evaluation_predictions.csv", dtype={"game_id": str})
    assert list(csv["game_id"]) == ["0022500001", "0022500002"] and list(csv["correct"]) == [1, 0]


def test_cold_load_then_cache_load(store):
    publish()
    cache = store / "state" / "reports" / "2025-26" / "held_out"
    for path in cache.iterdir():
        path.unlink()
    cold = report.load_report("2025-26", "held_out")
    assert cold["loaded_from"] == "store" and (cache / "report.json").is_file()
    warm = report.load_report("2025-26", "held_out")
    assert warm["loaded_from"] == "cache"
    assert {k: v for k, v in cold.items() if k != "loaded_from"} == {k: v for k, v in warm.items() if k != "loaded_from"}
    assert warm["report"]["correct"] == 1 and warm["predictions"]["rows"][0][0] == "0022500001"


def test_a_republished_report_replaces_the_cached_one(store):
    publish()
    publish([("0022500001", 1, 0.7)])
    (store / "state" / "reports" / "2025-26" / "held_out" / "report.json").write_text("{}")  # an old copy
    loaded = report.load_report("2025-26", "held_out")
    assert loaded["loaded_from"] == "store" and loaded["report"]["games_scored"] == 1


def test_a_report_removed_from_the_store_is_not_served(store):
    publish()
    (store / "models" / "reports" / "2025-26" / "held_out" / "report.json").unlink()
    assert report.load_report("2025-26", "held_out")["status"] == "unavailable"


def test_the_cache_serves_when_the_store_is_unreachable(store, monkeypatch):
    publish()

    def unreachable(name):
        raise report.StoreError("down")

    monkeypatch.setattr(report, "store_get", unreachable)
    assert report.load_report("2025-26", "held_out")["loaded_from"] == "cache (store unreachable)"


def test_a_csv_that_is_not_the_reports_is_refused(store):
    publish()
    (store / "models" / "reports" / "2025-26" / "held_out" / "evaluation_predictions.csv").write_text("x\n1\n")
    for path in (store / "state" / "reports" / "2025-26" / "held_out").iterdir():
        path.unlink()
    loaded = report.load_report("2025-26", "held_out")
    assert loaded["status"] == "unavailable" and "is not the file report.json names" in loaded["reason"]


def test_the_report_and_its_rows_must_agree(store):
    table = pd.DataFrame({"game_id": ["1", "1"], "home_win": [1, 0], "p_home_network": [0.6, 0.4],
                          "p_home_baseline": [0.56, 0.56]})
    built = {"season": "2025-26", "evaluation_type": "held_out", "games_scored": 2}
    with pytest.raises(ValueError, match="more than one row"):
        report.save_report(built, table)
    with pytest.raises(ValueError, match="scores 3 games"):
        report.save_report({**built, "games_scored": 3}, table.iloc[:1])


def test_the_trained_model_is_named_apart_from_the_reports(store):
    assert report.trained_model("2026-27") is None
    report.save_trained_model("2026-27", {"version": "v1", "run_id": "r"})
    assert report.trained_model("2026-27") == {"version": "v1", "run_id": "r"}
    assert (store / "models" / "models" / "2026-27.json").is_file()
