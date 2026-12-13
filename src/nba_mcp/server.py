"""The MCP server: serves the tools below over HTTP at /mcp (`nba-mcp-http`)."""

import json
import os
import shutil
import sys
from functools import cache
from pathlib import Path
from typing import Annotated, Any, Literal

import mlflow.pyfunc
import pandas as pd
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from nba_mcp import packaging, report
from nba_mcp.jobs import build_validation
from nba_mcp.jobs.features import build_features
from nba_mcp.jobs.training import source_path
from nba_mcp.modeling import PREGAME_FEATURES
from nba_mcp.teams import TEAMS

MODEL = None  # the 2026-27 MLflow pyfunc model; main_http loads it once


def fetch_model() -> Path:
    """The trained model's local copy, downloaded unless this version is already here."""
    path = report.state_dir() / "model"
    spec = path / "artifacts" / "spec.json"
    local = json.loads(spec.read_text())["model_version"] if spec.is_file() else None
    try:
        model = report.trained_model("2026-27")
    except report.StoreError as error:
        if local is None:
            sys.exit(str(error))
        print(f"Using the local model {local}: {error}", flush=True)
        return path
    if model is None:
        sys.exit("No 2026-27 model has been trained. Run `uv run nba-train` first.")
    if local != model["version"]:
        incoming = path.with_name("model.download")
        shutil.rmtree(incoming, ignore_errors=True)
        packaging.download(f"2026-27/{model['version']}", incoming)
        shutil.rmtree(path, ignore_errors=True)
        incoming.rename(path)
    return path


@cache
def load_players() -> pd.DataFrame:
    """Every player row of the source, read once per process."""
    return pd.read_parquet(source_path())


def game_features(home_team: str, away_team: str, game_date: str) -> pd.DataFrame:
    """The 91 features of one unplayed game (one row), built as training builds them."""
    players = load_players()
    team_ids = {}
    for side in ("home", "away"):
        team_ids |= dict(zip(players[f"{side}_tricode"], players[f"{side}_team_id"], strict=True))
    date = pd.Timestamp(game_date).normalize()
    game = {"game_id": "unplayed", "game_date": date,
            "season": f"{date.year - (date.month < 8)}-{(date.year + (date.month >= 8)) % 100:02d}",
            # Features use the date; the hour only has to be after the teams' earlier games.
            "tipoff_utc": (date + pd.Timedelta(hours=19)).tz_localize("America/New_York").tz_convert("UTC"),
            "home_team_id": team_ids[home_team], "away_team_id": team_ids[away_team]}
    rows = pd.concat([players, pd.DataFrame([game])], ignore_index=True)
    features = build_features(rows).set_index("game_id")
    return features.loc[["unplayed"], PREGAME_FEATURES].astype(float)


predictions = FastMCP("nba-predictions", log_level="WARNING", stateless_http=True, json_response=True)


@predictions.tool()
def get_2025_26_results() -> dict[str, Any]:
    """Results of the 2025-26 season notebook: trained through 2024-25, scored on 2025-26.

    Returns held_out.report (games_scored, correct, accuracy, log loss, Brier score, the
    always-pick-home baseline, and the test confusion_matrix and classification_report),
    held_out.predictions (every game: game_id, teams, actual home_win, p_home_network as the
    home-win probability, p_home_baseline, whether the pick was correct) and held_out.by_team
    (games and correct picks per team). report.splits has training (every earlier regular-season
    game) and evaluation (the season's regular-season games), each with its dates, games,
    accuracy, log loss, Brier score, confusion matrix and per-class report; only evaluation and
    the top-level accuracy describe the season. There is no validation group. loaded_from says whether the games came from the
    model store or the local cache. Loading trains nothing.
    """
    return {"season": "2025-26", "held_out": report.load_report("2025-26", "held_out")}


@predictions.tool()
def get_2026_27_results() -> dict[str, Any]:
    """2026-27 season to date: completed games only, scored by the 2026-27 season notebook's model.

    The model was trained before the season. `backtest` has report, predictions and by_team in
    the same form as get_2025_26_results; report.latest_game_date is the last game included. If its
    status is "unavailable" there is no season accuracy; give its reason.
    """
    return {"season": "2026-27", "backtest": report.load_report("2026-27", "backtest")}


@predictions.tool()
def get_validation(season: Literal["2025-26", "2026-27"]) -> dict[str, Any]:
    """Game-by-game results for one finished-games season: what the model predicted, who actually
    won, and whether it was right, plus precomputed summary numbers. Use it for any question about
    past accuracy, teams, or specific past games. Call it once per season, or for both seasons when
    comparing. Use the summary for totals and percentages; don't recount the rows.
    """
    path = build_validation.FOLDER / f"{season}.csv"
    games = pd.read_csv(path, dtype={"game_id": str})
    picked_home = games["predicted_winner"] == games["home_team"]

    def accuracy(correct):
        return float(correct.mean()) if len(correct) else None

    sides = [games[[side, "correct"]].set_axis(["team", "correct"], axis=1) for side in ("home_team", "away_team")]
    by_team = [{"team": team, "games": int(g.size), "correct": int(g.sum()), "accuracy": accuracy(g)}
               for team, g in pd.concat(sides).groupby("team")["correct"]]
    return {
        "season": season,
        "evaluation": "held-out season" if season == "2025-26" else "backtest of the preseason model",
        "summary": {
            "games": len(games), "correct": int(games["correct"].sum()), "accuracy": accuracy(games["correct"]),
            "home_court_baseline_accuracy": accuracy(games["actual_winner"] == games["home_team"]),
            "accuracy_when_picking_home": accuracy(games.loc[picked_home, "correct"]),
            "accuracy_when_picking_away": accuracy(games.loc[~picked_home, "correct"]),
            "by_team": sorted(by_team, key=lambda t: (-t["accuracy"], t["team"])),
        },
        "games_csv": path.read_text(),
    }


@predictions.tool()
def predict_matchup(
    home_team: Annotated[str, Field(description='Home team code, e.g. "BOS".')],
    away_team: Annotated[str, Field(description='Away team code, e.g. "DET".')],
    game_date: Annotated[str, Field(description="Date of the game (US Eastern), YYYY-MM-DD.")],
) -> dict[str, Any]:
    """Home-win probability for one 2026-27 game that has not been played.

    Call this only when the user has given both teams, which one is at home, and the date; there is
    no schedule tool, and the game is not checked against a schedule. Team form comes from games
    through last_data_date. Injury reports are not used. `inputs` has the model's 91 inputs for the
    two teams, e.g. home_pts_l10 and away_pts_l10 (averages over each team's last ten games).
    """
    if home_team not in TEAMS or away_team not in TEAMS or home_team == away_team:
        raise ValueError(f"Give two different team codes from: {', '.join(TEAMS)}")
    features = game_features(home_team, away_team, game_date)
    output = MODEL.predict(features)
    return {"home_team": home_team, "away_team": away_team, "game_date": game_date,
            "home_win_probability": float(output["home_win_probability"].iloc[0]),
            "model_version": output["model_version"].iloc[0],
            "last_data_date": str(load_players()["game_date"].max().date()),
            "inputs": features.iloc[0].round(4).to_dict()}


def main_http() -> None:
    global MODEL
    MODEL = mlflow.pyfunc.load_model(str(fetch_model()))
    predictions.settings.host = "127.0.0.1"
    predictions.settings.port = int(os.environ.get("NBA_MCP_PORT", "8010"))  # as in agent.mcp_url
    predictions.run(transport="streamable-http")


if __name__ == "__main__":
    main_http()
