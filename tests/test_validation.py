"""The exported game predictions, and the tool that summarises them."""

import pandas as pd
import pytest

from nba_mcp import report, server
from nba_mcp.jobs import build_validation

GAMES = [("0022600002", "2026-10-21", 0, 0.4996), ("0022600001", "2026-10-20", 1, 0.5),
         ("0022600003", "2026-10-21", 1, 0.30), ("0022600004", "2026-10-22", 0, 0.90)]
TEAMS = {"0022600001": "BOS DET", "0022600002": "DET MIA", "0022600003": "BOS MIA", "0022600004": "MIA DET"}
IDS = {"BOS": 1, "DET": 2, "MIA": 3}


@pytest.fixture
def saved(tmp_path, monkeypatch):
    """A saved 2026-27 report of four games, and a source with two player rows for each."""
    monkeypatch.setenv("NBA_MODEL_STORE", str(tmp_path / "models"))
    monkeypatch.setenv("NBA_SOURCE_PATH", str(tmp_path / "players.parquet"))
    monkeypatch.setattr(build_validation, "FOLDER", tmp_path / "validation")
    rows = [{"game_id": g, "home_tricode": t.split()[0], "away_tricode": t.split()[1],
             "home_team_id": IDS[t.split()[0]], "away_team_id": IDS[t.split()[1]], "player_id": p}
            for g, t in TEAMS.items() for p in (1, 2)]
    pd.DataFrame(rows).to_parquet(tmp_path / "players.parquet")
    save(GAMES)
    return tmp_path


def save(games):
    metrics = {"full_training_accuracy": 0.6, "validation_accuracy": 0.6, "training_games": 9, "validation_games": 2}
    table = report.with_picks(pd.DataFrame(games, columns=["game_id", "game_date", "home_win", "p_home_network"])
                              .assign(p_home_baseline=0.56, home_team=None, away_team=None))
    report.save_report(report.build_report(
        season="2026-27", run_id="r", model_version="v", training_cutoff="2026-04-12", evaluation_type="backtest",
        training=metrics, baseline_training=metrics, predictions=table), table)


def test_csv_has_one_row_per_game_in_order(saved, capsys):
    build_validation.ValidationBuilder().write("2026-27")
    assert (saved / "validation" / "2026-27.csv").read_text() == (
        "game_id,game_date,home_team_id,away_team_id,home_team,away_team,"
        "predicted_winner,actual_winner,correct,home_win_probability\n"
        "0022600001,2026-10-20,1,2,BOS,DET,BOS,BOS,1,0.5\n"
        "0022600002,2026-10-21,2,3,DET,MIA,MIA,MIA,1,0.5\n"  # 0.4996: picked before rounding
        "0022600003,2026-10-21,1,3,BOS,MIA,MIA,BOS,0,0.3\n"
        "0022600004,2026-10-22,3,2,MIA,DET,MIA,DET,0,0.9\n")
    assert "4 rows, accuracy 50.0000%, report 50.0000%" in capsys.readouterr().out


def test_missing_report_and_unknown_game_stop_the_job(saved):
    builder = build_validation.ValidationBuilder()
    with pytest.raises(SystemExit, match="No 2025-26 predictions to export"):
        builder.build("2025-26")
    save([*GAMES, ("0022699999", "2026-10-23", 1, 0.7)])
    with pytest.raises(SystemExit, match="not in players.parquet: 0022699999"):
        builder.build("2026-27")


def test_accuracy_that_differs_from_the_report_stops_the_job(saved, monkeypatch):
    loaded = report.load_report("2026-27", "backtest")
    loaded["report"]["accuracy"] = 0.75
    monkeypatch.setattr(report, "load_report", lambda *_: loaded)
    with pytest.raises(SystemExit, match="differs from the report"):
        build_validation.ValidationBuilder().build("2026-27")


def test_get_validation_summary(saved):
    build_validation.ValidationBuilder().write("2026-27")
    result = server.get_validation("2026-27")
    assert result["season"] == "2026-27" and result["evaluation"] == "backtest of the preseason model"
    assert result["summary"] == {
        "games": 4, "correct": 2, "accuracy": 0.5,
        "home_court_baseline_accuracy": 0.5,  # home won games 1 and 3
        "accuracy_when_picking_home": 0.5,  # picked games 1 (right) and 4 (wrong)
        "accuracy_when_picking_away": 0.5,  # picked games 2 (right) and 3 (wrong)
        "by_team": [{"team": "DET", "games": 3, "correct": 2, "accuracy": 2 / 3},
                    {"team": "BOS", "games": 2, "correct": 1, "accuracy": 0.5},
                    {"team": "MIA", "games": 3, "correct": 1, "accuracy": 1 / 3}]}
    assert result["games_csv"] == (saved / "validation" / "2026-27.csv").read_text()


def test_no_away_picks_has_no_accuracy(saved):
    save(GAMES[1:2])
    build_validation.ValidationBuilder().write("2026-27")
    assert server.get_validation("2026-27")["summary"]["accuracy_when_picking_away"] is None


def test_committed_files_match_the_known_results():
    for season, correct, games in (("2025-26", 856, 1230), ("2026-27", 215, 329)):
        summary = server.get_validation(season)["summary"]
        assert (summary["correct"], summary["games"]) == (correct, games)
        assert len(summary["by_team"]) == 30
