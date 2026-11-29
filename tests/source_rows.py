"""A small player-level source, with the columns the feature builder reads."""

import pandas as pd

from nba_mcp.jobs.features import PLAYER_STATS, SIDES, TEAM_STATS

PLAYERS = 9  # on each team; one more than a rotation
WARMUP = [(f"00214{n:05d}", f"2014-11-{n:02d}", "2014-15", n % 2) for n in range(1, 13)]


def player_rows(games) -> pd.DataFrame:
    """Teams 1 (home) and 2 (away): one row per player for each warm-up game and (id, date, season, home_win)."""
    rows = []
    for n, (game_id, date, season, home_win) in enumerate([*WARMUP, *games]):
        game = {"game_id": game_id, "season": season, "game_date": pd.Timestamp(date),
                "tipoff_utc": pd.Timestamp(f"{date}T23:00:00Z"), "home_team_id": 1, "away_team_id": 2,
                "home_tricode": "BOS", "away_tricode": "DET",
                "home_win": home_win}
        for k, side in enumerate(SIDES):
            game |= {f"{side}_{stat}": 20.0 + i + (n + k) % 3 for i, stat in enumerate(TEAM_STATS)}
            game |= {f"{side}_pts": 100.0 + (10 if (side == "home") == bool(home_win) else 0),
                     f"{side}_rotation_health": 10.0, f"{side}_rotation_health_low": 0.0,
                     f"{side}_health_report_available": 1.0}
        for team in (1, 2):
            for player in range(PLAYERS):
                stats = {stat: 1.0 + (n * team + i + player) % 7 for i, stat in enumerate(PLAYER_STATS)}
                rows.append({**game, "team_id": team, "player_id": 10 * team + player, **stats,
                             "minutes": 30.0 - 2 * player})
    return pd.DataFrame(rows)
