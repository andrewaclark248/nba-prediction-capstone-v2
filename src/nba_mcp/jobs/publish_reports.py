"""Publish the season notebooks' results as the app's season reports.

    uv run --with nbclient python scripts/run_season_notebooks.py        # writes data/notebook-runs/<time>/
    uv run python -m nba_mcp.jobs.publish_reports data/notebook-runs/<time> [--remove-stale]

Reads each notebook's outputs/<season>/report.json, evaluation_predictions.csv and
training_predictions.csv, checks the two groups (training: every eligible earlier regular-season game;
evaluation: every completed regular-season game of the season) against each other and against the
source Parquet file, recalculates every metric from the predictions, and only when both seasons pass
publishes report.json and evaluation_predictions.csv per season to the model store and the local cache.
Each is read back from the store and compared. Then the files that "Ask" reads are rebuilt.

With --remove-stale it then deletes every other file under reports/ in the store and in the local
cache: older report layouts and kinds. Nothing outside reports/ is touched. Trains nothing.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nba_mcp import report
from nba_mcp.jobs import build_validation, load_cross_validation
from nba_mcp.jobs.training import source_path

NOTEBOOKS = {"2025-26": "nba_win_prediction_2025_26.ipynb", "2026-27": "nba_win_prediction_2026_27.ipynb"}
SCOPES = {"2025-26": "full_season", "2026-27": "season_to_date"}
FEATURE_COUNT = 91
GROUPS = ("training", "evaluation")
REGULAR_SEASON_PREFIX = "002"
APP_COLUMNS = ["game_id", "game_date", "season", "home_team", "away_team", "home_win",
               "p_home_network", "p_home_baseline", "predicted_home_win", "correct"]


class Check:
    def __init__(self, season: str):
        self.season = season

    def __call__(self, ok, problem: str) -> None:
        if not ok:
            sys.exit(f"{self.season}: {problem}. Nothing was published.")


def source_games() -> pd.DataFrame:
    columns = ["game_id", "season", "game_date", "home_win", "home_tricode", "away_tricode"]
    players = pd.read_parquet(source_path(), columns=columns)
    games = players.drop_duplicates("game_id").astype({"game_id": str}).set_index("game_id")
    if games.index.duplicated().any():
        sys.exit(f"{source_path().name}: player rows disagree about a game.")
    return games


def recalculated(games: pd.DataFrame, probability_column: str) -> dict:
    """A group's numbers, recalculated from its predictions, in the notebook's form."""
    actual = games["home_win"].to_numpy(int)
    probability = games[probability_column].to_numpy(float)
    if not len(actual):
        return {"games": 0, "correct": None, "accuracy": None, "log_loss": None, "brier": None}
    picked = (probability >= 0.5).astype(int)
    log_loss, accuracy = report.metrics(actual, probability)
    counts = report.confusion_matrix(actual, picked)
    dates = pd.to_datetime(games["game_date"])
    return {"games": len(actual), "first_game_date": str(dates.min().date()),
            "latest_game_date": str(dates.max().date()), "correct": int((picked == actual).sum()),
            "accuracy": accuracy, "log_loss": log_loss,
            "brier": float(np.mean((probability - actual) ** 2)), "home_win_rate": float(actual.mean()),
            "confusion_matrix": {"labels": report.CLASS_LABELS, "rows": "Actual", "columns": "Predicted",
                                 "counts": counts},
            "classification_report": report.classification_rows(counts)}


def same(saved: dict, recalculated_: dict) -> bool:
    """The notebook's numbers equal the recalculated ones (floats to 1e-9)."""
    for key, value in recalculated_.items():
        mine = saved.get(key)
        if isinstance(value, float):
            if mine is None or abs(mine - value) > 1e-9:
                return False
        elif key == "classification_report":
            if any(r[k] != m[k] if not isinstance(m[k], float) else abs(r[k] - m[k]) > 1e-9
                   for r, m in zip(mine, value, strict=True) for k in m):
                return False
        elif mine != value:
            return False
    return True


def build(run: Path, season: str, games: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """One season's report and app CSV from a notebook run, checked and recalculated."""
    check = Check(season)
    folder = run / "outputs" / season.replace("-", "_")
    for name in (report.REPORT_FILE, report.PREDICTIONS_FILE, "training_predictions.csv"):
        check((folder / name).is_file(), f"{folder / name} not found; run scripts/run_season_notebooks.py")
    notebook = json.loads((folder / report.REPORT_FILE).read_text())
    rows = pd.read_csv(folder / report.PREDICTIONS_FILE, dtype={"game_id": str})
    training = pd.read_csv(folder / "training_predictions.csv", dtype={"game_id": str, "season": str})
    groups, run_info = notebook["splits"], notebook["training_run"]

    check(notebook["season"] == season, "the outputs are for another season")
    check(set(groups) == set(GROUPS), f"the groups are {sorted(groups)}, not training and evaluation")
    check(run_info["feature_count"] == FEATURE_COUNT, f"the notebook used {run_info['feature_count']} features")

    # Two groups: unique games, no overlap, training strictly before the first evaluation game.
    for name, group in (("training", training), ("evaluation", rows)):
        check(group["game_id"].is_unique, f"a {name} game appears twice")
        check(group["home_win"].notna().all(), f"a {name} game has no outcome")
        check(group["game_id"].str.startswith(REGULAR_SEASON_PREFIX).all(), f"a {name} game is not regular season")
    check(not set(training["game_id"]) & set(rows["game_id"]), "a game is in both groups")
    check(not len(rows) or pd.to_datetime(training["game_date"]).max() < pd.to_datetime(rows["game_date"]).min(),
          "a training game does not predate the first evaluation game")

    # Each group is exactly the source's eligible games, with the source's outcomes.
    regular = games[games.index.str.startswith(REGULAR_SEASON_PREFIX) & games["home_win"].notna()]
    expected = {"training": regular[(regular["season"] > report_warmup()) & (regular["season"] < season)],
                "evaluation": regular[regular["season"] == season]}
    for name, group in (("training", training), ("evaluation", rows)):
        check(set(group["game_id"]) == set(expected[name].index), f"the {name} games are not every eligible game")
        known = games.loc[group["game_id"]]
        check((known["home_win"].to_numpy(int) == group["home_win"].to_numpy(int)).all(),
              f"a {name} outcome differs from the source")

    network = rows["p_home_network"].to_numpy(float)
    baseline = rows["p_home_baseline"].to_numpy(float)
    check(np.isfinite(network).all() and ((network >= 0) & (network <= 1)).all(), "a probability is out of range")
    check(not len(rows) or (np.unique(baseline).size == 1
                            and abs(baseline[0] - training["home_win"].mean()) < 1e-12 and baseline[0] > 0.5),
          "the baseline is not the training home-win rate, above 0.5 (always picking home)")

    # Recalculate every number from the predictions and compare with the notebook's.
    fresh = {"training": recalculated(training, "p_home_network"), "evaluation": recalculated(rows, "p_home_network")}
    for name in GROUPS:
        check(same(groups[name], fresh[name]), f"the notebook's {name} results differ from its predictions")
        if fresh[name]["games"]:
            counts = fresh[name]["confusion_matrix"]["counts"]
            check(sum(map(sum, counts)) == fresh[name]["games"], f"the {name} confusion matrix does not total its games")
    evaluation, always_home = fresh["evaluation"], recalculated(rows, "p_home_baseline")
    check(len(rows) == notebook["games_scored"] == evaluation["games"], "the games scored disagree")
    for key in ("correct", "accuracy", "log_loss", "brier"):
        check(same({key: notebook[key]}, {key: evaluation[key]}), f"the season {key} differs from the predictions")
        check(same({key: notebook["baseline"][key]}, {key: always_home[key]}), f"the baseline {key} differs")
    check(not len(rows) or always_home["correct"] == int(rows["home_win"].sum()), "the baseline does not always pick home")
    check(notebook["confusion_matrix"] == evaluation.get("confusion_matrix"), "the season confusion matrix differs")
    check(notebook["training"]["training_games"] == len(training), "the training game count differs")

    picked = (network >= 0.5).astype(int)
    known = games.loc[rows["game_id"]]
    app_rows = rows.assign(
        game_date=pd.to_datetime(rows["game_date"]).dt.strftime("%Y-%m-%d"), season=season,
        home_team=known["home_tricode"].to_numpy(), away_team=known["away_tricode"].to_numpy(),
        predicted_home_win=picked, correct=(picked == rows["home_win"].to_numpy(int)).astype(int))[APP_COLUMNS]

    built = {
        **notebook,
        "schema_version": 3,
        "run_id": run.name,
        "model_version": f"notebook-{run.name}",
        "evaluation_type": report.REPORT_KINDS[season],
        "evaluation_scope": SCOPES[season],
        "splits": fresh,
        "source": {
            "notebook": f"notebooks/{NOTEBOOKS[season]}",
            "executed_notebook": str(run / NOTEBOOKS[season]),
            "run": run.name, "epochs": run_info["epochs"], "epoch_selection": run_info["epoch_selection"],
            "feature_count": run_info["feature_count"], "versions": run_info["versions"],
            "data_file": source_path().name,
            "data_sha256": hashlib.sha256(source_path().read_bytes()).hexdigest(),
        },
    }
    built.pop("predictions", None)  # save_report names the published CSV
    cross_validation = report.REPO_ROOT / "notebooks" / "outputs" / f"{season}_sliding_window.json"
    if cross_validation.is_file():
        built["cross_validation"] = load_cross_validation.read_results(season)
    return built, app_rows


def report_warmup() -> str:
    """The notebooks' warm-up season: its games only supply history."""
    return "2014-15"


def name_trained_models() -> None:
    """Keep the server's model: name it in models/<season>.json, from the older report if need be."""
    for season, kind in report.REPORT_KINDS.items():
        if report.trained_model(season) is not None:
            continue
        older = report.store_get(f"reports/{season}/{kind}.json")
        if older is None:
            print(f"Warning: no trained {season} model is named in {report.model_store()}.")
            continue
        old = json.loads(older)["report"]
        if not report.store_list(f"{season}/{old['model_version']}/"):
            print(f"Warning: {season} model package {old['model_version']} is not in the store.")
            continue
        report.save_trained_model(season, {
            "version": old["model_version"], "run_id": old["run_id"],
            "training_cutoff": old["training_cutoff"], "training": old["training"],
            "baseline_training": old["baseline"]["training"]})
        print(f"{season}: named model {old['model_version']} in {report.model_pointer(season)}")


def verify_published(season: str, kind: str, app_rows: pd.DataFrame) -> None:
    folder = report.report_folder(season, kind)
    stored_report = report.store_get(f"{folder}/{report.REPORT_FILE}")
    stored_csv = report.store_get(f"{folder}/{report.PREDICTIONS_FILE}")
    cache = report.cache_folder(season, kind)
    check = Check(season)
    check(stored_csv == report.predictions_csv(app_rows), "the published CSV differs from the one built")
    check(stored_report == (cache / report.REPORT_FILE).read_bytes()
          and stored_csv == (cache / report.PREDICTIONS_FILE).read_bytes(), "the cache differs from the store")
    print(f"{season}: published {report.model_store()}/{folder}/ and cached {cache}/")


def active_names() -> set[str]:
    return {f"{report.report_folder(s, k)}/{f}" for s, k in report.REPORT_KINDS.items()
            for f in (report.REPORT_FILE, report.PREDICTIONS_FILE)}


def remove_stale() -> None:
    """Delete report files that are not the active reports, in the store and the local cache."""
    keep = active_names()
    for name in report.store_list("reports/"):
        if name not in keep:
            report.store_delete(name)
            print(f"Removed {report.model_store()}/{name}")
    root = report.state_dir()
    cache = root / "reports"
    if cache.is_dir():
        for path in sorted(cache.rglob("*")):
            if path.is_file() and str(path.relative_to(root)) not in keep:
                path.unlink()
                print(f"Removed {path}")
        for path in sorted(cache.rglob("*"), reverse=True):
            if path.is_dir() and not any(path.iterdir()):
                path.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="a folder written by scripts/run_season_notebooks.py")
    parser.add_argument("--remove-stale", action="store_true",
                        help="then delete every other report file in the store and the local cache")
    args = parser.parse_args()
    games = source_games()
    built = {season: build(args.run.resolve(), season, games) for season in report.REPORT_KINDS}
    name_trained_models()  # before anything older is removed
    for season, (season_report, app_rows) in built.items():
        report.save_report(season_report, app_rows)
        verify_published(season, report.REPORT_KINDS[season], app_rows)
        print(f"  {season_report['games_scored']} games through {season_report['latest_game_date']}: "
              f"{season_report['correct']} correct ({season_report['accuracy']:.2%}), always picking home "
              f"{season_report['baseline']['accuracy']:.2%}")
    build_validation.main()
    if args.remove_stale:
        remove_stale()


if __name__ == "__main__":
    main()
