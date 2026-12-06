"""Player rows in, one row of pregame features per game out.

The source has one row per (game_id, player_id), with the game's details and both teams' box
scores repeated on each. The functions are the player-level Colab notebook's. Every history
stops before the game's tipoff; its own box score only reaches later games. The season notebooks
carry a copy of everything below the imports (`scripts/build_season_notebooks.py`).
"""

import numpy as np
import pandas as pd

from nba_mcp.modeling import GAME_COLUMNS, PREGAME_FEATURES

GAME_DETAILS = ["game_id", "season", "game_date", "tipoff_utc", "home_team_id",
                     "away_team_id", "home_win"]
SIDES = ("home", "away")
HEALTH_COLUMNS = [f"{side}_{c}" for c in ("rotation_health", "rotation_health_low",
                                          "health_report_available") for side in SIDES]
WARMUP_SEASON = "2014-15"  # supplies history only
WINDOW = 10
ROTATION = 8
REST_CAP = 7
MIN_GAP_HOURS = 6
ELO_START = 1500.0
ELO_K = 20.0
ELO_HOME_ADV = 70.0
ELO_CARRYOVER = 0.75
NO_INJURY_REPORT = {"rotation_health": 10.0, "rotation_health_low": 0.0,
                    "health_report_available": 0.0}  # the source's values without a report
TEAM_STATS = ["pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast",
              "stl", "blk", "tov", "pf"]
PLAYER_STATS = ["minutes", "pts", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "fgm",
                "fga", "fg3m", "fg3a", "ftm", "fta", "plus_minus"]
BOX_COLUMNS = [*GAME_DETAILS, *[f"{side}_{s}" for side in SIDES for s in TEAM_STATS]]


def unique_games(ac: pd.DataFrame) -> pd.DataFrame:
    """One row per game. Player rows must agree on their game's details."""
    games = ac[[*BOX_COLUMNS, *HEALTH_COLUMNS]].drop_duplicates()
    if games["game_id"].duplicated().any():
        raise ValueError("game columns differ between player rows of the same game")
    games = games.astype({"game_id": str, "season": str, "home_team_id": "int64",
                          "away_team_id": "int64"})
    for c in ["home_win", *BOX_COLUMNS[7:], *HEALTH_COLUMNS]:
        games[c] = games[c].astype(float)
    games["game_date"] = pd.to_datetime(games["game_date"])
    games["tipoff_utc"] = pd.to_datetime(games["tipoff_utc"], utc=True)
    return games.reset_index(drop=True)


def check_game_spacing(frame: pd.DataFrame, key: str, what: str) -> None:
    same = frame[key].eq(frame[key].shift(1))
    hours = (frame["tipoff"] - frame["tipoff"].shift(1)).dt.total_seconds() / 3600
    bad = same & ((frame["game_date"] <= frame["game_date"].shift(1)) | (hours < MIN_GAP_HOURS))
    if bad.any():
        raise ValueError(f"a {what}'s consecutive games fail the date or minimum tipoff gap check: "
                         f"{frame.loc[bad, 'game_id'].head().tolist()}")


def team_box_scores(games: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game, with the opponent's totals, in tipoff order."""
    sides = []
    for side, opp in (("home", "away"), ("away", "home")):
        t = pd.DataFrame({"game_id": games["game_id"], "season": games["season"],
                          "game_date": games["game_date"], "tipoff": games["tipoff_utc"],
                          "team_id": games[f"{side}_team_id"], "is_home": side == "home"})
        for s in TEAM_STATS:
            t[s] = games[f"{side}_{s}"]
            t[f"opp_{s}"] = games[f"{opp}_{s}"]
        sides.append(t)
    tg = pd.concat(sides, ignore_index=True)
    tg["win"] = (tg["pts"] > tg["opp_pts"]).astype(float)
    tg["margin"] = tg["pts"] - tg["opp_pts"]
    tg = tg.sort_values(["team_id", "tipoff", "game_id"], kind="mergesort").reset_index(drop=True)
    check_game_spacing(tg, "team_id", "team")
    return tg


def team_record_and_rest(tg: pd.DataFrame) -> pd.DataFrame:
    """Each team's record, margin and rest before the game."""
    out = pd.DataFrame(index=tg.index)
    team = tg.groupby("team_id", sort=False)
    prev_win = team["win"].shift(1)
    prev_margin = team["margin"].shift(1)
    out["win_pct_l10"] = prev_win.groupby(tg["team_id"]).transform(
        lambda s: s.rolling(WINDOW, min_periods=1).mean()).fillna(0.5)
    out["margin_l10"] = prev_margin.groupby(tg["team_id"]).transform(
        lambda s: s.rolling(WINDOW, min_periods=1).mean()).fillna(0.0)

    team_season = tg.groupby(["team_id", "season"], sort=False)
    out["games_season"] = team_season.cumcount()
    out["win_pct_season"] = team_season["win"].transform(
        lambda s: s.shift(1).expanding().mean()).fillna(0.5)
    out["margin_season"] = team_season["margin"].transform(
        lambda s: s.shift(1).expanding().mean()).fillna(0.0)

    days_off = (tg["game_date"] - team["game_date"].shift(1)).dt.days - 1
    prev_season = team["season"].shift(1)
    season_opener = prev_season.isna() | (prev_season != tg["season"])
    out["rest_days"] = np.where(season_opener, REST_CAP, days_off.clip(upper=REST_CAP))
    out["b2b"] = (out["rest_days"] == 0).astype(int)
    return out


def possessions(t: pd.DataFrame, p: str = "") -> pd.Series:
    return t[f"{p}fga"] + 0.44 * t[f"{p}fta"] - t[f"{p}oreb"] + t[f"{p}tov"]


def average_possessions(t: pd.DataFrame) -> pd.Series:
    return (possessions(t) + possessions(t, "opp_")) / 2


TEAM_FORM = {
    "pts_l10": (lambda t: t["pts"], None, ["pts"]),
    "opp_pts_l10": (lambda t: t["opp_pts"], None, ["pts"]),
    "net_rtg_l10": (lambda t: 100 * (t["pts"] - t["opp_pts"]), average_possessions,
                    ["pts", "fga", "fta", "oreb", "tov"]),
    "pace_l10": (average_possessions, None, ["fga", "fta", "oreb", "tov"]),
    "fg_pct_l10": (lambda t: t["fgm"], lambda t: t["fga"], ["fgm", "fga"]),
    "fg3_pct_l10": (lambda t: t["fg3m"], lambda t: t["fg3a"], ["fg3m", "fg3a"]),
    "ft_pct_l10": (lambda t: t["ftm"], lambda t: t["fta"], ["ftm", "fta"]),
    "efg_pct_l10": (lambda t: t["fgm"] + 0.5 * t["fg3m"], lambda t: t["fga"],
                    ["fgm", "fg3m", "fga"]),
    "ts_pct_l10": (lambda t: t["pts"], lambda t: 2 * (t["fga"] + 0.44 * t["fta"]),
                   ["pts", "fga", "fta"]),
    "fg3a_rate_l10": (lambda t: t["fg3a"], lambda t: t["fga"], ["fg3a", "fga"]),
    "ft_rate_l10": (lambda t: t["fta"], lambda t: t["fga"], ["fta", "fga"]),
    "opp_efg_pct_l10": (lambda t: t["opp_fgm"] + 0.5 * t["opp_fg3m"], lambda t: t["opp_fga"],
                        ["fgm", "fg3m", "fga"]),
    "oreb_pct_l10": (lambda t: t["oreb"], lambda t: t["oreb"] + t["opp_dreb"],
                     ["oreb", "dreb"]),
    "dreb_pct_l10": (lambda t: t["dreb"], lambda t: t["dreb"] + t["opp_oreb"],
                     ["dreb", "oreb"]),
    "reb_l10": (lambda t: t["reb"], None, ["reb"]),
    "ast_l10": (lambda t: t["ast"], None, ["ast"]),
    "ast_ratio_l10": (lambda t: t["ast"], lambda t: t["fgm"], ["ast", "fgm"]),
    "stl_l10": (lambda t: t["stl"], None, ["stl"]),
    "blk_l10": (lambda t: t["blk"], None, ["blk"]),
    "tov_l10": (lambda t: t["tov"], None, ["tov"]),
    "tov_rate_l10": (lambda t: t["tov"], lambda t: t["fga"] + 0.44 * t["fta"] + t["tov"],
                     ["tov", "fga", "fta"]),
    "opp_tov_rate_l10": (lambda t: t["opp_tov"],
                         lambda t: t["opp_fga"] + 0.44 * t["opp_fta"] + t["opp_tov"],
                         ["tov", "fga", "fta"]),
    "pf_l10": (lambda t: t["pf"], None, ["pf"]),
}


def previous_team_total(tg: pd.DataFrame, values: pd.Series) -> pd.Series:
    prev = values.groupby(tg["team_id"]).shift(1)
    out = prev.groupby(tg["team_id"]).rolling(WINDOW, min_periods=1).sum()
    return out.reset_index(level=0, drop=True).sort_index()


def team_form(tg: pd.DataFrame) -> pd.DataFrame:
    """Each team's box-score averages over its previous ten games."""
    one = pd.Series(1.0, index=tg.index)
    has_10_earlier = previous_team_total(tg, one) >= WINDOW
    out = pd.DataFrame(index=tg.index)
    for name, (numerator, denominator, _stats) in TEAM_FORM.items():
        num = numerator(tg)
        den = one if denominator is None else denominator(tg)
        ok = num.notna() & den.notna()
        value = previous_team_total(tg, num.where(ok)) / previous_team_total(tg, den.where(ok))
        out[name] = value.where(has_10_earlier & (previous_team_total(tg, ok.astype(float)) > 0))
    return out


STRATEGY_MIN_GAMES = 5
STRATEGY_STATS = ["fga", "fgm", "fg3a", "fta", "oreb", "ast", "tov", "opp_dreb", "opp_pts"]
STRATEGIES = {  # (metric, lowest percentile, highest percentile): every rule must hold
    "pace_and_space": [("pace", 70, 100), ("fg3a_rate", 60, 100)],
    "three_point_heavy": [("fg3a_rate", 80, 100)],
    "paint_attack": [("ft_rate", 75, 100), ("fg3a_rate", 0, 40)],
    "crash_the_glass": [("oreb_pct", 80, 100)],
    "grind_it_out": [("pace", 0, 25), ("opp_pts_per_100", 0, 40)],
    "ball_movement": [("ast_rate", 80, 100)],
}


def strategy_percentiles(tg: pd.DataFrame) -> pd.DataFrame:
    """Each team's style before each of its games, ranked against every team's as of that date.

    A team's style is its previous ten games this season, on earlier dates. A team with fewer
    than five has no percentile and is not ranked. The rules are the data pipeline's.
    """
    done = tg[tg["pts"].notna()].sort_values(["season", "team_id", "tipoff"], kind="mergesort")
    team_season = done.groupby(["season", "team_id"], sort=False)
    w = team_season[STRATEGY_STATS].rolling(WINDOW, min_periods=1).sum()
    w = w.reset_index(level=[0, 1], drop=True).reindex(done.index)
    n = (team_season.cumcount() + 1).clip(upper=WINDOW)
    poss = w["fga"] - w["oreb"] + w["tov"] + 0.44 * w["fta"]
    style = pd.DataFrame({
        "pace": poss / n, "fg3a_rate": w["fg3a"] / w["fga"], "ft_rate": w["fta"] / w["fga"],
        "oreb_pct": w["oreb"] / (w["oreb"] + w["opp_dreb"]),
        "opp_pts_per_100": 100 * w["opp_pts"] / poss, "ast_rate": w["ast"] / w["fgm"]})
    ranked = list(style)
    style = style.where(n >= STRATEGY_MIN_GAMES)
    style = style.assign(games=n, season=done["season"], team_id=done["team_id"],
                         last_date=done["game_date"])

    # Every team of the season on every date of the season, with its latest earlier game.
    dates = tg[["season", "game_date"]].drop_duplicates()
    teams = tg[["season", "team_id"]].drop_duplicates()
    asof = pd.merge_asof(dates.merge(teams, on="season").sort_values("game_date"),
                         style.sort_values("last_date"), left_on="game_date",
                         right_on="last_date", by=["season", "team_id"],
                         allow_exact_matches=False)
    day = asof.groupby(["season", "game_date"])[ranked]
    asof[ranked] = (day.rank(pct=True, method="average") * 100).round(1)
    out = tg[["season", "game_date", "team_id"]].merge(
        asof.drop(columns="last_date"), on=["season", "game_date", "team_id"], how="left",
        validate="one_to_one")
    return out.set_index(tg.index)[["games", *ranked]]


def team_strategy(tg: pd.DataFrame) -> pd.DataFrame:
    """Coaching-strategy flags (1/0), all 0 with strategy_available 0 below five earlier games."""
    style = strategy_percentiles(tg)
    available = style["games"] >= STRATEGY_MIN_GAMES
    out = pd.DataFrame(index=tg.index)
    for name, rules in STRATEGIES.items():
        flag = available
        for metric, low, high in rules:
            flag = flag & style[metric].between(low, high)
        out[f"strategy_{name}"] = flag.astype(int)
    out["strategy_available"] = available.astype(int)
    return out


ROTATION_SUMS = ["minutes", "pts", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf", "fg3m",
                 "plus_minus"]
ROTATION_RATIOS = {"fg_pct": (lambda p: p["fgm"], lambda p: p["fga"], ["fgm", "fga"]),
                   "fg3_pct": (lambda p: p["fg3m"], lambda p: p["fg3a"], ["fg3m", "fg3a"]),
                   "ft_pct": (lambda p: p["ftm"], lambda p: p["fta"], ["ftm", "fta"]),
                   "ts_pct": (lambda p: p["pts"], lambda p: 2 * (p["fga"] + 0.44 * p["fta"]),
                              ["pts", "fga", "fta"])}


def player_box_scores(ac: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """One row per player per game, in tipoff order."""
    p = ac[["game_id", "team_id", "player_id", *PLAYER_STATS]].copy()
    p = p[p["player_id"].notna()]  # an unplayed game's row has no player
    p = p.astype({"game_id": str, "team_id": "int64", "player_id": "int64"})
    if p.duplicated(["game_id", "player_id"]).any():
        raise ValueError("the source has duplicate (game_id, player_id) rows")
    for c in PLAYER_STATS:
        p[c] = p[c].astype(float)
    when = games.set_index("game_id")
    p["tipoff"] = p["game_id"].map(when["tipoff_utc"])
    p["game_date"] = p["game_id"].map(when["game_date"])
    p = p.sort_values(["player_id", "tipoff", "game_id"], kind="mergesort").reset_index(drop=True)
    check_game_spacing(p, "player_id", "player")
    return p


def recent_player_total(values: pd.Series, players: pd.Series) -> np.ndarray:
    total = values.groupby(players).cumsum()
    return (total - total.groupby(players).shift(WINDOW).fillna(0)).to_numpy()


def recent_player_stats(p: pd.DataFrame) -> pd.DataFrame:
    """Each player's totals over the ten games ending with this one."""
    values = {s: p[s] for s in ROTATION_SUMS}
    for name, (made, attempted, cols) in ROTATION_RATIOS.items():
        ok = p[cols].notna().all(axis=1)
        values[f"{name}_made"] = made(p).where(ok)
        values[f"{name}_att"] = attempted(p).where(ok)
    out = p[["game_id", "player_id", "team_id"]].copy()
    player = p["player_id"]

    for name, v in values.items():
        out[f"{name}_sum"] = recent_player_total(v.fillna(0.0), player)
        out[f"{name}_n"] = recent_player_total(v.notna().astype(float), player)
    return out


def select_rotations(tg: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """Each team's eight players with the most minutes in its previous ten games."""
    tg = tg.assign(k=tg.groupby("team_id").cumcount(), tg_row=tg.index)
    team_rows = p.merge(tg[["game_id", "team_id", "k"]], on=["game_id", "team_id"],
                        validate="many_to_one")
    windows = []
    for ahead in range(1, WINDOW + 1):
        w = team_rows[["team_id", "player_id", "minutes"]].copy()
        w["k"] = team_rows["k"] + ahead
        windows.append(w)
    w = pd.concat(windows, ignore_index=True)
    w["minutes"] = w["minutes"].fillna(0.0)
    cand = w.groupby(["team_id", "k", "player_id"], as_index=False).agg(
        team_min=("minutes", "sum"), team_games=("minutes", "size"))
    all_min = w.groupby(["team_id", "k"])["minutes"].sum().rename("all_min").reset_index()
    cand = cand.merge(all_min, on=["team_id", "k"])
    cand = cand.merge(tg[["team_id", "k", "tg_row", "game_date", "tipoff"]],
                      on=["team_id", "k"])
    cand = cand[cand["k"] >= WINDOW]

    cand["day_before"] = (cand["game_date"] - pd.Timedelta(days=1)).astype("datetime64[ns]")
    last = p[["player_id", "game_id", "team_id", "game_date", "tipoff"]].rename(columns={
        "game_id": "last_game_id", "team_id": "last_team_id", "game_date": "last_date",
        "tipoff": "last_tipoff"})
    last["last_date"] = last["last_date"].astype("datetime64[ns]")
    last = last.sort_values("last_date", kind="mergesort")
    cand = pd.merge_asof(cand.sort_values("day_before", kind="mergesort"), last,
                         left_on="day_before", right_on="last_date", by="player_id",
                         direction="backward")
    if cand["last_tipoff"].isna().any():
        raise ValueError("a rotation candidate has no earlier game")
    if (cand["last_date"] >= cand["game_date"].astype("datetime64[ns]")).any():
        raise ValueError("a rotation candidate's latest game is not on an earlier date")
    if ((cand["tipoff"] - cand["last_tipoff"]).dt.total_seconds() / 3600 < MIN_GAP_HOURS).any():
        raise ValueError("a player's earlier game had not finished before tipoff")

    still_here = cand["last_team_id"] == cand["team_id"]
    cand = cand[still_here].sort_values(["tg_row", "team_min", "player_id"],
                                        ascending=[True, False, True], kind="mergesort")
    return cand.groupby("tg_row", sort=False).head(ROTATION).reset_index(drop=True)


def rotation_stats(tg: pd.DataFrame, members: pd.DataFrame, own: pd.DataFrame) -> pd.DataFrame:
    """A rotation's players' own recent games, as of their last game before this one."""
    m = members.merge(own.drop(columns="team_id").rename(columns={"game_id": "last_game_id"}),
                      on=["player_id", "last_game_id"], validate="many_to_one")
    for s in ROTATION_SUMS:
        m[s] = (m[f"{s}_sum"] / m[f"{s}_n"]).where(m[f"{s}_n"] > 0)
    by = m.groupby("tg_row")
    out = pd.DataFrame(index=tg.index)
    for s in ROTATION_SUMS:
        out[f"rotation_{s}_l10"] = by[s].sum(min_count=1)
    for name in ROTATION_RATIOS:
        att = by[f"{name}_att_sum"].sum()
        out[f"rotation_{name}_l10"] = (by[f"{name}_made_sum"].sum() / att).where(att > 0)
    out["rotation_minutes_share_l10"] = by["team_min"].sum() / by["all_min"].first()
    out["rotation_availability_l10"] = by["team_games"].mean() / WINDOW
    out["top_scorer_pts_l10"] = by["pts"].max()
    return out


def pregame_elo(games: pd.DataFrame) -> pd.DataFrame:
    """Both teams' Elo ratings before each game."""
    g = games.sort_values(["game_date", "game_id"], kind="mergesort").reset_index(drop=True)
    rating: dict = {}
    current = None
    home_pre, away_pre = [], []
    for season, h, a, hp, ap in zip(g["season"], g["home_team_id"], g["away_team_id"],
                                    g["home_pts"], g["away_pts"], strict=True):
        if season != current:
            if current is not None:
                rating = {t: ELO_START + ELO_CARRYOVER * (r - ELO_START)
                          for t, r in rating.items()}
            current = season
        rh, ra = rating.setdefault(h, ELO_START), rating.setdefault(a, ELO_START)
        home_pre.append(rh)
        away_pre.append(ra)
        margin = hp - ap
        if np.isnan(margin):  # not played yet: no rating changes
            continue
        expected = 1.0 / (1.0 + 10.0 ** ((ra - rh - ELO_HOME_ADV) / 400.0))
        mult = (abs(margin) + 3.0) ** 0.8 / (7.5 + 0.006 * abs(rh - ra))
        delta = ELO_K * mult * (float(margin > 0) - expected)
        rating[h], rating[a] = rh + delta, ra - delta
    out = pd.DataFrame({"game_id": g["game_id"], "home_elo": home_pre, "away_elo": away_pre})
    out["diff_elo"] = out["home_elo"] - out["away_elo"]
    return out


def build_features(players: pd.DataFrame) -> pd.DataFrame:
    """One row per game after the warm-up season, from every player row.

    A game that has not been played is one row with its details, no home_win, box score or
    player. Without its own health values it gets those of a game with no injury report.
    """
    games = unique_games(players)
    unplayed = games["home_win"].isna()
    for c in HEALTH_COLUMNS:
        games.loc[unplayed & games[c].isna(), c] = NO_INJURY_REPORT[c.split("_", 1)[1]]
    if not unplayed.any():
        games["home_win"] = games["home_win"].astype("int64")
    tg = team_box_scores(games)
    p = player_box_scores(players, games)
    members = select_rotations(tg, p)
    per_team = pd.concat([tg[["game_id", "is_home"]], team_record_and_rest(tg), team_form(tg),
                          team_strategy(tg), rotation_stats(tg, members, recent_player_stats(p))], axis=1)
    table = games[["game_id", "season", "game_date", "home_win", *HEALTH_COLUMNS]].copy()
    for side, is_home in (("home", True), ("away", False)):
        rows = per_team[per_team["is_home"] == is_home].drop(columns="is_home")
        rows = rows.set_index("game_id").add_prefix(f"{side}_")
        table = table.join(rows, on="game_id")
    table = table.copy()
    for c in ("win_pct_l10", "margin_l10", "win_pct_season", "margin_season"):
        table[f"diff_{c}"] = table[f"home_{c}"] - table[f"away_{c}"]
    table = table.merge(pregame_elo(games)[["game_id", "diff_elo"]], on="game_id", how="left",
                        validate="one_to_one")
    table = table[table["season"] > WARMUP_SEASON]
    return table.sort_values(["game_date", "game_id"], kind="stable")[
        [*GAME_COLUMNS, *PREGAME_FEATURES]].reset_index(drop=True)
