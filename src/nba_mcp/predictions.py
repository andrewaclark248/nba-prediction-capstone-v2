"""Load one experiment's evaluation_predictions.csv into typed rows. No scoring here."""

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_COLUMNS = ("season", "game_id", "home_win", "p_home_network")


@dataclass(frozen=True)
class GamePrediction:
    season: str  # e.g. "2025-26"
    game_id: str  # string: NBA ids have leading zeros
    home_win: int  # 1 if the home team won, else 0
    p_home_network: float  # model's probability that the home team wins


EXPERIMENT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def experiments_dir() -> Path:
    default_dir = REPO_ROOT / "data" / "experiments"
    return Path(os.environ.get("NBA_EXPERIMENTS_DIR", default_dir))


def list_experiments() -> list[str]:
    """Experiment ids that have an evaluation_predictions.csv, in reverse name order."""
    found = experiments_dir().glob("*/evaluation_predictions.csv")
    ids = [path.parent.name for path in found]
    return sorted((i for i in ids if EXPERIMENT_ID.fullmatch(i)), reverse=True)


def list_seasons(experiment_id: str) -> list[str]:
    """Seasons present in one experiment's file, newest first."""
    games = load_predictions(predictions_path(experiment_id))
    return sorted({game.season for game in games}, reverse=True)


def predictions_path(experiment_id: str) -> Path:
    """Map an experiment id to <experiments dir>/<experiment_id>/evaluation_predictions.csv."""
    if not EXPERIMENT_ID.fullmatch(experiment_id):
        raise ValueError(f"Invalid experiment_id: {experiment_id!r}")
    return experiments_dir() / experiment_id / "evaluation_predictions.csv"


def load_predictions(path: Path) -> list[GamePrediction]:
    """Read every row (all seasons). Raise on missing columns or invalid values."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLUMNS if c not in columns]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")

        games = []
        for row in reader:
            game = GamePrediction(
                season=row["season"],
                game_id=row["game_id"],
                home_win=int(row["home_win"]),
                p_home_network=float(row["p_home_network"]),
            )
            # The probability check also rejects NaN.
            if game.home_win not in (0, 1) or not 0 <= game.p_home_network <= 1:
                raise ValueError(f"{path}:{reader.line_num} has an invalid value: {game}")
            games.append(game)
        return games
