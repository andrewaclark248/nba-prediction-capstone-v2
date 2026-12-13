"""Train the two season model packages (`nba-train`), and score 2026-27 games (`nba-evaluate`).

Both only read the player-level source. `features` turns it into one row per game, and
`modeling.prepare_games` makes the notebook's checks. Their evaluations go to each model's
MLflow run only: the app's season reports come from the season notebooks
(`scripts/run_season_notebooks.py`, then `jobs/publish_reports.py`).
"""

import argparse
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import botocore.exceptions
import mlflow
import numpy as np
import pandas as pd

from nba_mcp import modeling, packaging, report, schedule
from nba_mcp.jobs import features
from nba_mcp.schedule import REPO_ROOT

SOURCE_NAME = "all_combined-final.parquet"


def source_path() -> Path:
    """Finished games: one row per player per game."""
    return Path(os.environ.get("NBA_SOURCE_PATH", REPO_ROOT / "data" / SOURCE_NAME))


def load_games() -> pd.DataFrame:
    """One row per game, with features built from every player row of the source."""
    path = source_path()
    if not path.is_file():
        sys.exit(f"{path} not found. Set NBA_SOURCE_PATH.")
    print(f"Source file: {path}")
    players = pd.read_parquet(path)
    print(f"Player rows loaded: {len(players):,}")
    print(f"Distinct games loaded: {players['game_id'].nunique():,}")
    games = modeling.prepare_games(features.build_features(players))
    print(f"Games with features: {len(games):,} "
          f"(the {features.WARMUP_SEASON} season only supplies history)", flush=True)
    return games


def set_tracking() -> None:
    report.state_dir().mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI",
                                           f"sqlite:///{report.state_dir() / 'mlflow.db'}"))


def train(season: str, games: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Train, track and publish one season's model: (model, held-out predictions)."""
    print(f"\nTraining the {season} model")
    splits = modeling.split_season(games, season)
    training = pd.concat([splits["fit"], splits["validation"]])
    cutoff = str(training["game_date"].max().date())
    set_tracking()
    name, location = f"nba-home-win-{season}", f"{report.model_store()}/tracking/{season}"
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        mlflow.create_experiment(name, artifact_location=location)
    elif experiment.artifact_location != location:
        sys.exit(f"{name} already stores artifacts in {experiment.artifact_location}, not {location}. "
                 "Use a different NBA_STATE_DIR for a different NBA_MODEL_STORE.")
    mlflow.set_experiment(name)

    with mlflow.start_run(run_name=f"through {cutoff}") as run:
        version = f"{season}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{run.info.run_id[:8]}"
        mlflow.log_params({
            "season": season, "source_file": source_path().name, "training_cutoff": cutoff,
            "seed": modeling.SEED,
            "batch_size": modeling.BATCH_SIZE, "learning_rate": modeling.LEARNING_RATE,
            "weight_decay": modeling.WEIGHT_DECAY, "patience": modeling.PATIENCE,
            "max_epochs": modeling.MAX_EPOCHS, "features": len(modeling.PREGAME_FEATURES),
            "validation_fraction": modeling.VALIDATION_FRACTION,
            "fit_games": len(splits["fit"]), "validation_games": len(splits["validation"]),
        })
        inputs, mean, std = modeling.scale_features(splits)
        network = modeling.build_model(len(modeling.PREGAME_FEATURES))
        history, best_epoch = modeling.fit_network(network, inputs, splits)
        for epoch in history:
            mlflow.log_metrics({k: v for k, v in epoch.items() if k != "epoch"}, step=epoch["epoch"])
        mlflow.log_metric("best_epoch", best_epoch)
        (baseline_row, network_row), held_out = modeling.evaluate_season(season, network, inputs, splits)

        # Publish, then check the published copy against the trained network.
        with tempfile.TemporaryDirectory() as folder:
            built, published = Path(folder, "built"), Path(folder, "published")
            packaging.build_package(built, network, mean, std, {
                "model_version": version, "season": season, "training_cutoff": cutoff,
                "home_win_rate": float(training["home_win"].mean())})
            packaging.publish(built, f"{season}/{version}")
            packaging.download(f"{season}/{version}", published)
            packaging.check_predictions(packaging.load_predictor(published)(splits["validation"]),
                                        modeling.predict(network, inputs["validation"]), version)
        mlflow.set_tags({"model_version": version, "model_uri": f"{report.model_store()}/{season}/{version}"})
        model = {"version": version, "run_id": run.info.run_id, "training_cutoff": cutoff,
                 "training": report.training_metrics(network_row, splits),
                 "baseline_training": report.training_metrics(baseline_row, splits)}
        report.save_trained_model(season, model)
    print(f"{season}: {len(training):,} training games, of which {len(splits['validation']):,} are "
          f"validation games · validation accuracy {model['training']['validation_accuracy']:.2%}")
    return model, game_predictions(held_out, version)


def game_predictions(games: pd.DataFrame, version: str) -> pd.DataFrame:
    """The report's game rows, with teams where known."""
    predictions = schedule.add_teams(games[["game_id", "game_date", "season", "home_win",
                                            "p_home_network", "p_home_baseline"]])
    return report.with_picks(predictions.assign(
        game_date=predictions["game_date"].dt.date.astype(str), model_version=version))


def log_report(model: dict, season: str, kind: str, predictions: pd.DataFrame, reason=None) -> None:
    """Build one evaluation and log it to the model's MLflow run. The app's reports are unchanged."""
    built = report.build_report(
        season=season, run_id=model["run_id"], model_version=model["version"],
        training_cutoff=model["training_cutoff"], evaluation_type=kind, training=model["training"],
        baseline_training=model["baseline_training"], predictions=predictions, unavailable_reason=reason)
    saved = {"status": built["status"], "reason": built["unavailable_reason"], "report": built}
    set_tracking()
    client, run = mlflow.MlflowClient(), model["run_id"]
    client.log_dict(run, saved, f"{kind}/report.json")
    client.log_dict(run, {"confusion_matrix": built["confusion_matrix"]}, f"{kind}/confusion_matrix.json")
    client.log_text(run, predictions.to_csv(index=False), f"{kind}/predictions.csv")
    for name in ("accuracy", "correct", "games_scored", "log_loss", "brier"):
        if built[name] is not None:
            client.log_metric(run, f"{kind}_{name}", built[name])
    for name in ("full_training_accuracy", "validation_accuracy"):
        client.log_metric(run, name, built["training"][name])


def evaluate_2026_27(games: pd.DataFrame, model: dict) -> None:
    """Backtest the 2026-27 model on that season's finished games."""
    finished = games[games.season == "2026-27"]
    scored = finished.assign(p_home_network=np.nan, p_home_baseline=np.nan)
    if len(finished):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "model")
            packaging.download(f"2026-27/{model['version']}", path)
            output = packaging.load_predictor(path)(finished)
        scored["p_home_network"] = output["home_win_probability"].to_numpy(float)
        scored["p_home_baseline"] = output["baseline_probability"].to_numpy(float)
    log_report(model, "2026-27", "backtest", game_predictions(scored, model["version"]),
               "No 2026-27 games have finished.")
    print(f"Logged the 2026-27 backtest of {model['version']} to MLflow run {model['run_id']}.")


def train_models(retrain: bool) -> None:
    """Train each model that has not been trained yet, or both again."""
    games = load_games()
    if not retrain and report.trained_model("2025-26"):
        print("2025-26 is already trained; keeping it.")
    else:
        model, predictions = train("2025-26", games)
        log_report(model, "2025-26", "held_out", predictions)
    if not retrain and report.trained_model("2026-27"):
        print("2026-27 is already trained; keeping it.")
    else:
        model, _ = train("2026-27", games)
        evaluate_2026_27(games, model)


def evaluate() -> None:
    model = report.trained_model("2026-27")
    if model is None:
        sys.exit("No 2026-27 model has been trained. Run `uv run nba-train` first.")
    evaluate_2026_27(load_games(), model)


def _run(command) -> None:
    try:
        command()
    except (report.StoreError, botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError,
            ValueError) as error:
        sys.exit(f"Failed: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train each season model that is not yet trained.")
    parser.add_argument("--retrain", action="store_true", help="train and publish both again")
    arguments = parser.parse_args()
    _run(lambda: train_models(arguments.retrain))


def main_evaluate() -> None:
    _run(evaluate)
