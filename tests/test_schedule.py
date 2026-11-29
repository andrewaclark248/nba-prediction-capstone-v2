"""The schedule functions: what is left, who plays whom, and when."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_mcp import schedule

GAMES = [("3", 9, "BOS", "DET"), ("1", 2, "DET", "BOS"), ("2", 4, "BOS", "NYK"), ("4", 5, "MIA", "UTA"),
         ("0", -2, "DET", "MIA")]  # (game_id, days from now, home, away); the last has been played


@pytest.fixture
def path(tmp_path, monkeypatch):
    path = tmp_path / "schedule.csv"
    monkeypatch.setenv("NBA_SCHEDULE_PATH", str(path))
    monkeypatch.setenv("NBA_GAMES_PATH", str(tmp_path / "none.csv"))
    now = datetime.now(UTC)
    rows = [(g, "2026-27", (now + timedelta(days=d)).date(), (now + timedelta(days=d)).isoformat(), home, away)
            for g, d, home, away in GAMES]
    pd.DataFrame(rows, columns=["game_id", "season", "game_date", "tipoff_utc", "home_tricode", "away_tricode"]
                 ).to_csv(path, index=False)
    return path


def test_played_games_and_other_seasons_are_excluded(path):
    assert list(schedule.remaining_games()["game_id"]) == ["1", "2", "4", "3"]
    other = pd.read_csv(path, dtype=str).assign(season="2025-26")
    other.to_csv(path, index=False)
    assert schedule.remaining_games().empty


def test_opponents_are_the_teams_still_to_play(path):
    assert schedule.opponents("BOS") == ["DET", "NYK"]
    assert schedule.opponents("DET") == ["BOS"]  # MIA has been played
    assert schedule.opponents("LAL") == []


def test_games_between_either_home_side_soonest_first(path):
    expected = [("1", "DET", "BOS"), ("3", "BOS", "DET")]
    for pair in (("BOS", "DET"), ("DET", "BOS")):
        found = schedule.games_between(*pair)
        assert list(found[["game_id", "home_team", "away_team"]].itertuples(index=False, name=None)) == expected
    assert schedule.games_between("DET", "MIA").empty


def test_missing_schedule_says_how_to_create_it(path):
    path.unlink()
    with pytest.raises(FileNotFoundError, match="^Run scripts/build_schedule.py to create the schedule.$"):
        schedule.remaining_games()
    games = schedule.add_teams(pd.DataFrame({"game_id": ["1"]}))  # reports do not need it
    assert games["home_team"].isna().all()


def test_teams_are_added_to_past_games(path):
    games = schedule.add_teams(pd.DataFrame({"game_id": ["0", "x"]}))
    assert list(games["home_team"])[0] == "DET" and list(games["away_team"])[0] == "MIA"
    assert games["home_team"].isna()[1]
