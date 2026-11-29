"""Evaluation logic. Plain Python: knows nothing about MCP, files or CSV."""

from collections.abc import Iterable
from dataclasses import dataclass

from nba_mcp.predictions import GamePrediction


@dataclass(frozen=True)
class SeasonEvaluation:
    season: str
    games_evaluated: int
    correct_predictions: int
    accuracy: float | None  # fraction 0.0-1.0; None when no games were evaluated


def evaluate_season(games: Iterable[GamePrediction], season: str) -> SeasonEvaluation:
    """Score the model's picks for one season.

    - Only games whose ``season`` equals the requested season count.
    - ``p_home_network`` of 0.5 or higher predicts a home win.
    - Zero games evaluated: ``accuracy`` is None (there is nothing to measure).
    - Games evaluated but none correct: ``accuracy`` is 0.0.
    """
    # TODO: implement the evaluation logic.
    raise NotImplementedError("evaluate_season is not implemented yet")
