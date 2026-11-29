"""Red until evaluate_season is implemented."""

from nba_mcp.evaluation import SeasonEvaluation, evaluate_season
from nba_mcp.predictions import GamePrediction


def game(game_id: str, home_win: int, p_home: float, season: str = "2025-26") -> GamePrediction:
    return GamePrediction(season, game_id, home_win, p_home)


def test_counts_correct_home_and_away_picks():
    games = [
        game("001", 1, 0.80),  # picks home, home won: correct
        game("002", 0, 0.20),  # picks away, away won: correct
        game("003", 1, 0.40),  # picks away, home won: wrong
        game("004", 0, 0.70),  # picks home, away won: wrong
        game("005", 0, 0.10),  # picks away, away won: correct
    ]
    assert evaluate_season(games, "2025-26") == SeasonEvaluation("2025-26", 5, 3, 0.6)


def test_probability_of_exactly_half_picks_home():
    assert evaluate_season([game("001", 1, 0.5)], "2025-26").correct_predictions == 1
    assert evaluate_season([game("001", 0, 0.5)], "2025-26").correct_predictions == 0


def test_only_the_requested_season_is_counted():
    games = [
        game("001", 1, 0.9, season="2024-25"),  # correct
        game("002", 1, 0.9, season="2025-26"),  # correct
        game("003", 0, 0.9, season="2025-26"),  # wrong
    ]
    assert evaluate_season(games, "2025-26") == SeasonEvaluation("2025-26", 2, 1, 0.5)
    assert evaluate_season(games, "2024-25") == SeasonEvaluation("2024-25", 1, 1, 1.0)


def test_zero_games_has_no_accuracy():
    games = [game("001", 1, 0.9, season="2024-25")]
    assert evaluate_season(games, "2025-26") == SeasonEvaluation("2025-26", 0, 0, None)


def test_zero_correct_has_zero_accuracy():
    games = [game("001", 1, 0.1), game("002", 0, 0.9)]
    result = evaluate_season(games, "2025-26")
    assert result == SeasonEvaluation("2025-26", 2, 0, 0.0)
    assert result.accuracy is not None
