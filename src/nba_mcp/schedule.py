"""Games with teams and tipoff times.

`scripts/build_schedule.py` writes the 2026-27 schedule. Both CSVs have the columns game_id, season,
game_date, tipoff_utc, home_tricode and away_tricode.
"""

import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ["game_id", "season", "game_date", "tipoff_utc", "home_team", "away_team"]


def schedule_path() -> Path:
    """The 2026-27 schedule."""
    return Path(os.environ.get("NBA_SCHEDULE_PATH", REPO_ROOT / "data" / "schedule_2026_27.csv"))


def games_path() -> Path:
    """Teams for past games (the report's games have no team columns)."""
    return Path(os.environ.get("NBA_GAMES_PATH", REPO_ROOT / "data" / "games.csv"))


def read_games(path: Path) -> pd.DataFrame:
    games = pd.read_csv(path, dtype={"game_id": str, "game_date": str}).rename(
        columns={"home_tricode": "home_team", "away_tricode": "away_team"})[COLUMNS]
    games["tipoff_utc"] = pd.to_datetime(games["tipoff_utc"], utc=True, format="ISO8601")
    return games


def remaining_games() -> pd.DataFrame:
    """2026-27 games that have not tipped off, soonest first."""
    path = schedule_path()
    if not path.is_file():
        raise FileNotFoundError("Run scripts/build_schedule.py to create the schedule.")
    games = read_games(path)
    games = games[(games["season"] == "2026-27") & (games["tipoff_utc"] > datetime.now(UTC))]
    return games.sort_values(["tipoff_utc", "game_id"]).reset_index(drop=True)


def opponents(team: str, games: pd.DataFrame | None = None) -> list[str]:
    """Teams that `team` still plays. `games` is remaining_games(), if already loaded."""
    games = remaining_games() if games is None else games
    return sorted({*games.loc[games["home_team"] == team, "away_team"],
                   *games.loc[games["away_team"] == team, "home_team"]})


def games_between(team_1: str, team_2: str, games: pd.DataFrame | None = None) -> pd.DataFrame:
    """The two teams' remaining games, whichever is at home, soonest first."""
    games = remaining_games() if games is None else games
    pair = {team_1, team_2}
    return games[games["home_team"].isin(pair) & games["away_team"].isin(pair)].reset_index(drop=True)


def add_teams(predictions: pd.DataFrame) -> pd.DataFrame:
    """Add home_team and away_team where known; the schedule wins where both files have a game."""
    files = [read_games(path) for path in (schedule_path(), games_path()) if path.is_file()]
    teams = pd.concat([pd.DataFrame(columns=COLUMNS), *files]).drop_duplicates("game_id").set_index("game_id")
    return predictions.assign(
        home_team=predictions["game_id"].map(teams["home_team"]).astype(object),
        away_team=predictions["game_id"].map(teams["away_team"]).astype(object),
    )
