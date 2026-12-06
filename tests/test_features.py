"""Features from player rows: one row per game, using only what was known before tipoff."""

import numpy as np
import pandas as pd
import pytest
from source_rows import PLAYERS, WARMUP, player_rows

from nba_mcp import server
from nba_mcp.jobs import training
from nba_mcp.jobs.features import (
    HEALTH_COLUMNS, NO_INJURY_REPORT, STRATEGIES, build_features, team_box_scores, team_strategy,
    unique_games,
)
from nba_mcp.modeling import GAME_COLUMNS, PREGAME_FEATURES

GAMES = [(f"00215{n:05d}", f"2015-11-{n:02d}", "2015-16", (n // 2) % 2) for n in range(1, 7)]
TEAM_BOX = ["home_pts", "away_pts", "home_fgm", "home_oreb", "away_tov"]
PLAYER_BOX = ["minutes", "pts", "ast", "plus_minus", "fgm"]


def by_game(players):
    return build_features(players).set_index("game_id")


def test_one_row_per_game_after_the_warm_up():
    players = player_rows(GAMES)
    before = players.copy()
    table = build_features(players)
    assert list(table.columns) == [*GAME_COLUMNS, *PREGAME_FEATURES]
    assert list(table["game_id"]) == [g[0] for g in GAMES]
    assert list(table["home_win"]) == [g[3] for g in GAMES]
    assert np.isfinite(table[PREGAME_FEATURES].to_numpy(float)).all()
    pd.testing.assert_frame_equal(players, before)  # the source rows are not changed


@pytest.mark.parametrize("columns", [TEAM_BOX, PLAYER_BOX])
def test_a_games_own_box_score_only_reaches_later_games(columns):
    players = player_rows(GAMES)
    original, game_id = by_game(players), GAMES[2][0]
    players.loc[players["game_id"] == game_id, columns] *= 3
    changed = by_game(players)
    upto, later = [g[0] for g in GAMES[:3]], [g[0] for g in GAMES[3:]]
    pd.testing.assert_frame_equal(changed.loc[upto], original.loc[upto])
    for game in later:
        assert not changed.loc[game].equals(original.loc[game])


def test_outcome_and_who_played_are_not_inputs():
    players = player_rows(GAMES)
    original, game_id = by_game(players), GAMES[-1][0]
    last = players["game_id"] == game_id
    players.loc[last, "home_win"] = 1 - players.loc[last, "home_win"]
    players = players[~(last & (players["player_id"] % 10 == 0))]  # each team's leader sits out
    pd.testing.assert_series_equal(by_game(players).loc[game_id, PREGAME_FEATURES],
                                   original.loc[game_id, PREGAME_FEATURES])


def test_every_rotation_players_own_history_counts():
    players = player_rows(GAMES)
    game_id = GAMES[-1][0]
    original = by_game(players).loc[game_id, PREGAME_FEATURES]
    earlier = players["game_id"] == GAMES[-2][0]
    for player in range(PLAYERS):
        more = players.copy()
        more.loc[earlier & (more["player_id"] == 10 + player), "dreb"] += 10
        gained = by_game(more).loc[game_id, PREGAME_FEATURES] - original
        in_rotation = player < 8  # the ninth has the fewest minutes
        assert gained["home_rotation_dreb_l10"] == pytest.approx(1.0 if in_rotation else 0.0)
        assert gained["away_rotation_dreb_l10"] == 0


def test_bad_sources_are_rejected():
    players = player_rows(GAMES)
    with pytest.raises(ValueError, match="duplicate"):
        build_features(pd.concat([players, players.head(1)]))
    players.loc[0, "home_pts"] += 1
    with pytest.raises(ValueError, match="differ between player rows"):
        build_features(players)


def test_training_loads_the_player_level_file(tmp_path, monkeypatch, capsys):
    path = tmp_path / "players.parquet"
    player_rows(GAMES).to_parquet(path)
    saved = path.read_bytes()
    monkeypatch.setenv("NBA_SOURCE_PATH", str(path))
    assert len(training.load_games()) == len(GAMES)
    printed = capsys.readouterr().out
    loaded = len(WARMUP) + len(GAMES)
    assert f"Source file: {path}" in printed
    assert f"Player rows loaded: {loaded * 2 * PLAYERS}" in printed
    assert f"Distinct games loaded: {loaded}" in printed
    assert path.read_bytes() == saved

    path.unlink()
    with pytest.raises(SystemExit, match="NBA_SOURCE_PATH"):
        training.load_games()


# --- games that have not been played ------------------------------------------------------


def as_unplayed(players, game_id, keep=()):
    """Replace a finished game's rows with the one row of an unplayed game."""
    details = ["game_id", "season", "game_date", "tipoff_utc", "home_team_id", "away_team_id", *keep]
    row = players.loc[players["game_id"] == game_id, details].head(1)
    return pd.concat([players[players["game_id"] != game_id], row], ignore_index=True)


def assert_parity(players, game_id):
    finished = by_game(players).loc[game_id]
    unplayed = by_game(as_unplayed(players, game_id, HEALTH_COLUMNS)).loc[game_id]
    assert np.isnan(unplayed["home_win"])
    for feature in PREGAME_FEATURES:
        assert unplayed[feature] == finished[feature], feature

    # Health comes from an injury report, so without one only those six may differ.
    without = by_game(as_unplayed(players, game_id)).loc[game_id]
    for feature in PREGAME_FEATURES:
        expected = NO_INJURY_REPORT[feature.split("_", 1)[1]] if feature in HEALTH_COLUMNS else finished[feature]
        assert without[feature] == expected, feature


def test_an_unplayed_game_gets_the_features_training_gave_it():
    players = player_rows(GAMES)
    assert_parity(players, GAMES[-1][0])
    assert_parity(players, GAMES[2][0])  # later games in the file are not inputs


@pytest.mark.skipif(not training.source_path().is_file(), reason="the source file is not here")
def test_a_finished_2026_27_game_as_unplayed():
    players = pd.read_parquet(training.source_path())
    assert_parity(players[players["season"] > "2024-25"], "0022600196")


def test_an_unplayed_game_does_not_change_ratings():
    players = player_rows(GAMES)
    table = by_game(as_unplayed(players, GAMES[-2][0]))
    assert np.isfinite(table.loc[GAMES[-1][0], "diff_elo"])


def test_the_matchup_tool_appends_the_game_training_would_see(monkeypatch):
    players = player_rows(GAMES)
    game_id, date = GAMES[-1][:2]
    monkeypatch.setattr(server, "load_players", lambda: players[players["game_id"] != game_id])
    row = server.game_features("BOS", "DET", date)
    expected = by_game(as_unplayed(players, game_id)).loc[[game_id], PREGAME_FEATURES].astype(float)
    assert list(row.columns) == PREGAME_FEATURES
    np.testing.assert_array_equal(row.to_numpy(), expected.to_numpy())


# --- coaching-strategy flags ----------------------------------------------------------------


def test_strategy_flags_need_five_earlier_games_this_season():
    table = by_game(player_rows(GAMES))
    for side in ("home", "away"):
        assert list(table[f"{side}_strategy_available"]) == [0, 0, 0, 0, 0, 1]  # the warm-up is another season
        flags = table[[f"{side}_strategy_{name}" for name in STRATEGIES]]
        assert not flags.iloc[:5].to_numpy().any()
        assert set(np.unique(flags)) <= {0, 1}


def test_strategy_flags_rank_the_teams_as_of_the_date():
    players = player_rows(GAMES)
    players["home_fg3a"] *= 3  # team 1 shoots far more threes in every game
    last = by_game(players).loc[GAMES[-1][0]]
    assert last["home_strategy_three_point_heavy"] == 1  # percentile 100 of two teams
    assert last["away_strategy_three_point_heavy"] == 0  # percentile 50

    players.loc[players["game_id"] == GAMES[-1][0], "home_fg3a"] = 0  # its own game is not an input
    assert by_game(players).loc[GAMES[-1][0], "home_strategy_three_point_heavy"] == 1


def test_inputs_have_each_strategy_for_both_teams():
    names = [f"{side}_strategy_{s}" for s in [*STRATEGIES, "available"] for side in ("home", "away")]
    assert PREGAME_FEATURES[-14:] == names
    assert len(PREGAME_FEATURES) == len(set(PREGAME_FEATURES)) == 105


@pytest.mark.skipif(not training.source_path().is_file(), reason="the source file is not here")
def test_strategy_flags_match_the_data_pipelines():
    players = pd.read_parquet(training.source_path())
    tg = team_box_scores(unique_games(players))
    ours = pd.concat([tg[["game_id", "is_home"]], team_strategy(tg)], axis=1).set_index("game_id")
    source = players.drop_duplicates("game_id").set_index("game_id")
    for side, is_home in (("home", True), ("away", False)):
        mine = ours[ours["is_home"] == is_home]
        for name in STRATEGIES:
            theirs = source[f"{side}_strategy_{name}"].reindex(mine.index).astype("Float64")
            assert (theirs.notna() == (mine["strategy_available"] == 1)).all()
            assert (mine[f"strategy_{name}"] == theirs.fillna(0)).all(), name
