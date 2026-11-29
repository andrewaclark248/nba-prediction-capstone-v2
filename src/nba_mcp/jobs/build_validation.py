"""Export the saved reports' game predictions to jobs/validation/<season>.csv.

    uv run python -m nba_mcp.jobs.build_validation

Trains nothing and loads no model. Rerun it after `nba-evaluate` updates the 2026-27 backtest.
"""

import sys
from pathlib import Path

import pandas as pd

from nba_mcp import report
from nba_mcp.jobs.training import source_path

FOLDER = Path(__file__).parent / "validation"
REPORTS = {"2025-26": "held_out", "2026-27": "backtest"}
TEAM_COLUMNS = ["home_team_id", "away_team_id", "home_tricode", "away_tricode"]
COLUMNS = ["game_id", "game_date", "home_team_id", "away_team_id", "home_team", "away_team",
           "predicted_winner", "actual_winner", "correct", "home_win_probability"]


class ValidationBuilder:
    def __init__(self):
        games = pd.read_parquet(source_path(), columns=["game_id", *TEAM_COLUMNS])
        self.teams = games.drop_duplicates("game_id").astype({"game_id": str}).set_index("game_id")

    def build(self, season: str) -> pd.DataFrame:
        """One row per game in the season's saved report, checked against its accuracy."""
        saved = report.load_report(season, REPORTS[season])
        if saved["status"] != "available":
            sys.exit(f"No {season} predictions to export: {saved['reason']}")
        games = pd.DataFrame(saved["predictions"]["rows"], columns=saved["predictions"]["columns"])
        unknown = games.loc[~games["game_id"].isin(self.teams.index), "game_id"]
        if len(unknown):
            sys.exit(f"{season} games not in {source_path().name}: {', '.join(unknown)}")
        teams = self.teams.loc[games["game_id"]].reset_index(drop=True)
        games = games[["game_id", "game_date", "home_win", "p_home_network"]].join(teams).rename(
            columns={"home_tricode": "home_team", "away_tricode": "away_team"})
        home, away = games["home_team"], games["away_team"]
        games["predicted_winner"] = home.where(games["p_home_network"] >= 0.5, away)
        games["actual_winner"] = home.where(games["home_win"] == 1, away)
        games["correct"] = (games["predicted_winner"] == games["actual_winner"]).astype(int)
        games["home_win_probability"] = games["p_home_network"].round(3)
        accuracy, reported = games["correct"].mean(), saved["report"]["accuracy"]
        print(f"{season}: {len(games):,} rows, accuracy {accuracy:.4%}, report {reported:.4%}")
        if accuracy != reported:
            sys.exit(f"{season}: the rows' accuracy differs from the report's.")
        return games[COLUMNS].sort_values(["game_date", "game_id"]).reset_index(drop=True)

    def write(self, season: str) -> None:
        games = self.build(season)
        FOLDER.mkdir(exist_ok=True)
        games.to_csv(FOLDER / f"{season}.csv", index=False)
        print(f"Wrote {FOLDER / f'{season}.csv'}")


def main() -> None:
    builder = ValidationBuilder()
    for season in REPORTS:
        builder.write(season)


if __name__ == "__main__":
    main()
