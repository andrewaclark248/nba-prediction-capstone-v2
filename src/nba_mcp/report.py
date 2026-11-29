"""Season reports: built when a model is evaluated, saved to the model store, loaded for the app.

Loading a report never trains or calls a model. The season notebooks carry copies of
`classification_rows`, `confusion_matrix`, `build_report` and `training_metrics`
(`scripts/build_season_notebooks.py` puts them there), so those use only numpy and the
notebook's `metrics`.
"""

import json
import os
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import boto3
import botocore.exceptions
import numpy as np
import pandas as pd

from nba_mcp.modeling import metrics
from nba_mcp.predictions import REPO_ROOT

# --- building ------------------------------------------------------------------------------

CLASS_LABELS = ["Away win", "Home win"]  # class 0, class 1


def confusion_matrix(actual, predicted):
    """Integer counts. Rows are actual outcomes, columns are predicted outcomes."""
    return [[int(np.sum((actual == a) & (predicted == p))) for p in (0, 1)] for a in (0, 1)]


def classification_rows(counts):
    """Precision, recall and F1 per class; None where a class has nothing to divide by."""
    rows = []
    for k, label in enumerate(CLASS_LABELS):
        hit, support = counts[k][k], sum(counts[k])
        picked = counts[0][k] + counts[1][k]
        rows.append({
            "class": label,
            "precision": hit / picked if picked else None,
            "recall": hit / support if support else None,
            "f1": 2 * hit / (picked + support) if picked + support else None,
            "support": support,
        })
    return rows


def build_report(*, season, run_id, model_version, training_cutoff, evaluation_type, training,
                 baseline_training, predictions, unavailable_reason=None):
    """One season's report. `predictions` has home_win, p_home_network and p_home_baseline."""
    report = {
        "season": season, "run_id": run_id, "model_version": model_version,
        "training_cutoff": training_cutoff, "evaluation_type": evaluation_type,
        "status": "available", "unavailable_reason": None,
        "training": training, "games_scored": len(predictions), "correct": None,
        "accuracy": None, "log_loss": None, "brier": None,
        "baseline": {"training": baseline_training, "correct": None, "accuracy": None,
                     "log_loss": None, "brier": None},
        "classification_report": None, "confusion_matrix": None,
    }
    if not len(predictions):
        report["status"] = "unavailable"
        report["unavailable_reason"] = unavailable_reason or f"No {season} games have been scored."
        return report

    actual = predictions["home_win"].to_numpy(int)
    for target, column in ((report, "p_home_network"), (report["baseline"], "p_home_baseline")):
        probability = predictions[column].to_numpy(float)
        target["log_loss"], target["accuracy"] = metrics(actual, probability)
        target["correct"] = int(np.sum((probability >= 0.5) == actual))
        target["brier"] = float(np.mean((probability - actual) ** 2))
    counts = confusion_matrix(actual, (predictions["p_home_network"].to_numpy(float) >= 0.5).astype(int))
    report["classification_report"] = classification_rows(counts)
    report["confusion_matrix"] = {
        "labels": CLASS_LABELS, "rows": "Actual", "columns": "Predicted", "counts": counts,
    }
    return report


def training_metrics(score_row, splits):
    """The notebook's two training-period accuracies, from one of its score rows."""
    return {
        "full_training_accuracy": score_row["Full training accuracy"],
        "validation_accuracy": score_row["Validation accuracy"],
        "training_games": len(splits["fit"]) + len(splits["validation"]),
        "validation_games": len(splits["validation"]),
    }


def with_picks(predictions: pd.DataFrame) -> pd.DataFrame:
    """Add the predicted class and whether it was right."""
    picked = (predictions["p_home_network"].astype(float) >= 0.5).astype(int)
    return predictions.assign(predicted_home_win=picked,
                              correct=(picked == predictions["home_win"]).astype(int))


def team_records(predictions: pd.DataFrame) -> list[dict]:
    """Correct picks per team, when teams are known. Each game counts once for both teams."""
    sides = [predictions[[side, "correct"]].set_axis(["team", "correct"], axis=1)
             for side in ("home_team", "away_team")]
    by_team = pd.concat(sides).dropna(subset=["team"]).groupby("team")["correct"]
    return [{"team": team, "games": int(g.size), "correct": int(g.sum())} for team, g in by_team]


def _table(frame: pd.DataFrame) -> dict:
    """A frame as columns and rows, with values shared by every game given once (it is shorter)."""
    shared = {c: frame[c].iloc[0] for c in ("season", "model_version", "p_home_baseline")
              if c in frame and frame[c].nunique() == 1}
    frame = frame.drop(columns=list(shared))
    values = frame.astype(object).where(frame.notna(), None)
    return {"every_game": {c: v.item() if hasattr(v, "item") else v for c, v in shared.items()},
            "columns": list(frame.columns), "rows": values.to_numpy().tolist()}


# --- saving and loading ---------------------------------------------------------------------


class StoreError(Exception):
    """The model store could not be reached or read; the message says why."""


def state_dir() -> Path:
    """Local files: the model's copy and the MLflow database."""
    return Path(os.environ.get("NBA_STATE_DIR", REPO_ROOT / "data" / "state"))


def model_store() -> str:
    """Where models and reports are kept: an s3:// URI or a local folder."""
    location = os.environ.get("NBA_MODEL_STORE", "s3://nba-capstone-trained-models")
    return location.rstrip("/") if "://" in location else Path(location).resolve().as_uri()


def _s3(store: str, name: str) -> dict:
    bucket, _, prefix = store.removeprefix("s3://").partition("/")
    return {"Bucket": bucket, "Key": f"{prefix}/{name}".lstrip("/")}


def _file(store: str, name: str) -> Path:
    return Path(url2pathname(urlparse(store).path), name)


def save_report(report: dict, predictions: pd.DataFrame) -> dict:
    """Save one report with its game predictions, in the form the MCP tools return."""
    saved = {"status": report["status"], "reason": report["unavailable_reason"], "report": report,
             "predictions": _table(predictions),
             "by_team": team_records(predictions) if len(predictions) else []}
    body = json.dumps(saved, default=lambda value: value.item())
    store, name = model_store(), f"reports/{report['season']}/{report['evaluation_type']}.json"
    if store.startswith("s3://"):
        boto3.client("s3").put_object(**_s3(store, name), Body=body.encode(),
                                      ContentType="application/json")
    else:
        path = _file(store, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    return saved


def read_report(season: str, kind: str) -> dict | None:
    """A saved report, or None if it has not been saved. Kinds: held_out, backtest."""
    store, name = model_store(), f"reports/{season}/{kind}.json"
    try:
        if store.startswith("s3://"):
            client = boto3.client("s3")
            try:
                body = client.get_object(**_s3(store, name))["Body"].read()
            except client.exceptions.NoSuchKey:
                return None
        else:
            path = _file(store, name)
            if not path.is_file():
                return None
            body = path.read_bytes()
        return json.loads(body)
    except (OSError, ValueError, botocore.exceptions.BotoCoreError,
            botocore.exceptions.ClientError) as error:
        raise StoreError(f"Could not read {name} from {store}: {error}") from error


def load_report(season: str, kind: str) -> dict:
    """A saved report for the app; when there is none, the same form with the reason."""
    try:
        saved, reason = read_report(season, kind), f"No {season} {kind.replace('_', '-')} report is saved."
    except StoreError as error:
        saved, reason = None, str(error)
    return saved or {"status": "unavailable", "reason": reason, "report": None, "predictions": None,
                     "by_team": []}


def trained_model(season: str) -> dict | None:
    """The season's trained model, as named by its saved report."""
    saved = read_report(season, "held_out" if season == "2025-26" else "backtest")
    if saved is None:
        return None
    report = saved["report"]
    return {"version": report["model_version"], "run_id": report["run_id"],
            "training_cutoff": report["training_cutoff"], "training": report["training"],
            "baseline_training": report["baseline"]["training"]}
