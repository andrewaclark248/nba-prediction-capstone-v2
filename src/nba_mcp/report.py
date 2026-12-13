"""Season reports: built from the season notebooks' outputs, saved to the model store and a local
cache, loaded for the app (`jobs/publish_reports.py` publishes them).

Loading a report never trains or calls a model. The season notebooks carry copies of
`classification_rows`, `confusion_matrix`, `build_report` and `training_metrics`
(`scripts/build_season_notebooks.py` puts them there), so those use only numpy and the
notebook's `metrics`.
"""

import hashlib
import io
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
from nba_mcp.schedule import REPO_ROOT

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
#
# Each season's report is two artifacts, in the model store and in a local cache:
#   <store>/reports/<season>/<kind>/report.json                  the report, with predictions.sha256
#   <store>/reports/<season>/<kind>/evaluation_predictions.csv   one row per scored game
#   <NBA_STATE_DIR>/reports/<season>/<kind>/...                  the same two files
# REPORT_KINDS lists the reports the app shows. The trained models the server loads are named
# separately, in <store>/models/<season>.json.

REPORT_KINDS = {"2025-26": "held_out", "2026-27": "backtest"}
REPORT_FILE, PREDICTIONS_FILE = "report.json", "evaluation_predictions.csv"
REQUIRED_COLUMNS = ["game_id", "home_win", "p_home_network", "p_home_baseline"]


class StoreError(Exception):
    """The model store could not be reached or read; the message says why."""


def state_dir() -> Path:
    """Local files: the model's copy, the report cache and the MLflow database."""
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


_STORE_ERRORS = (OSError, botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError)


def store_get(name: str) -> bytes | None:
    """One object of the model store, or None if it is not there."""
    store = model_store()
    try:
        if store.startswith("s3://"):
            client = boto3.client("s3")
            try:
                return client.get_object(**_s3(store, name))["Body"].read()
            except client.exceptions.NoSuchKey:
                return None
        path = _file(store, name)
        return path.read_bytes() if path.is_file() else None
    except _STORE_ERRORS as error:
        raise StoreError(f"Could not read {name} from {store}: {error}") from error


def store_put(name: str, body: bytes, content_type: str) -> None:
    store = model_store()
    if store.startswith("s3://"):
        boto3.client("s3").put_object(**_s3(store, name), Body=body, ContentType=content_type)
    else:
        path = _file(store, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)


def store_list(prefix: str) -> list[str]:
    """Names of every object under a prefix, relative to the store."""
    store = model_store()
    if store.startswith("s3://"):
        location = _s3(store, prefix)
        root = location["Key"][: len(location["Key"]) - len(prefix)]
        pages = boto3.client("s3").get_paginator("list_objects_v2").paginate(
            Bucket=location["Bucket"], Prefix=location["Key"])
        return sorted(item["Key"][len(root):] for page in pages for item in page.get("Contents", []))
    base, folder = _file(store, ""), _file(store, prefix)
    return sorted(str(p.relative_to(base)) for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else []


def store_delete(name: str) -> None:
    store = model_store()
    if store.startswith("s3://"):
        boto3.client("s3").delete_object(**_s3(store, name))
    else:
        _file(store, name).unlink(missing_ok=True)


def report_folder(season: str, kind: str) -> str:
    return f"reports/{season}/{kind}"


def cache_folder(season: str, kind: str) -> Path:
    return state_dir() / "reports" / season / kind


def _sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _write_atomically(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.partial")
    partial.write_bytes(body)
    partial.replace(path)


def write_cache(season: str, kind: str, report_body: bytes, predictions_body: bytes) -> None:
    """The local copy of one report's artifacts; report.json goes last, so it marks a whole copy."""
    folder = cache_folder(season, kind)
    _write_atomically(folder / PREDICTIONS_FILE, predictions_body)
    _write_atomically(folder / REPORT_FILE, report_body)


def _read_cache(season: str, kind: str) -> tuple[bytes, bytes] | None:
    """The cached artifacts, if both are there and the CSV is the one the report names."""
    folder = cache_folder(season, kind)
    try:
        report_body = (folder / REPORT_FILE).read_bytes()
        predictions_body = (folder / PREDICTIONS_FILE).read_bytes()
        expected = json.loads(report_body)["predictions"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (report_body, predictions_body) if _sha256(predictions_body) == expected else None


def predictions_csv(predictions: pd.DataFrame) -> bytes:
    return predictions.to_csv(index=False).encode()


def read_predictions(body: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(body), dtype={"game_id": str, "game_date": str})


def _saved(report: dict, predictions: pd.DataFrame) -> dict:
    """A report and its games in the form the MCP tools return."""
    return {"status": report["status"], "reason": report["unavailable_reason"], "report": report,
            "predictions": _table(predictions),
            "by_team": team_records(predictions) if len(predictions) else []}


def save_report(report: dict, predictions: pd.DataFrame) -> dict:
    """Publish one report and its game predictions to the model store, then refresh the cache.

    The CSV is written first and report.json, which names the CSV's SHA-256, last.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in predictions]
    if missing:
        raise ValueError(f"The predictions have no {', '.join(missing)} column.")
    if predictions["game_id"].duplicated().any():
        raise ValueError("The predictions have more than one row for a game.")
    if report["games_scored"] != len(predictions):
        raise ValueError(f"The report scores {report['games_scored']} games; the CSV has {len(predictions)}.")
    predictions_body = predictions_csv(predictions)
    report = {**report, "predictions": {"file": PREDICTIONS_FILE, "games": len(predictions),
                                        "sha256": _sha256(predictions_body)}}
    report_body = json.dumps(report, indent=2, allow_nan=False,
                             default=lambda value: value.item()).encode()
    season, kind = report["season"], report["evaluation_type"]
    folder = report_folder(season, kind)
    store_put(f"{folder}/{PREDICTIONS_FILE}", predictions_body, "text/csv")
    store_put(f"{folder}/{REPORT_FILE}", report_body, "application/json")
    write_cache(season, kind, report_body, predictions_body)
    return _saved(report, read_predictions(predictions_body))


def read_artifacts(season: str, kind: str) -> tuple[bytes, bytes, str] | None:
    """(report.json, CSV, where the CSV came from), or None if the store has no such report.

    The store's report.json is always read, so a report removed or replaced there is not served
    from the cache. The CSV comes from the cache when the cached report.json is the same; otherwise
    both are downloaded and cached. When the store cannot be reached, a whole cached copy is used.
    """
    cached = _read_cache(season, kind)
    folder = report_folder(season, kind)
    try:
        report_body = store_get(f"{folder}/{REPORT_FILE}")
    except StoreError:
        if cached is None:
            raise
        return (*cached, "cache (store unreachable)")
    if report_body is None:
        return None
    if cached is not None and cached[0] == report_body:
        return (*cached, "cache")
    predictions_body = store_get(f"{folder}/{PREDICTIONS_FILE}")
    try:
        expected = json.loads(report_body)["predictions"]["sha256"]
    except (ValueError, KeyError, TypeError) as error:
        raise StoreError(f"{folder}/{REPORT_FILE} in {model_store()} does not name its CSV.") from error
    if predictions_body is None or _sha256(predictions_body) != expected:
        raise StoreError(f"{folder}/{PREDICTIONS_FILE} in {model_store()} is missing or is not "
                         f"the file {REPORT_FILE} names.")
    write_cache(season, kind, report_body, predictions_body)
    return report_body, predictions_body, "store"


def read_report(season: str, kind: str) -> dict | None:
    """A saved report, in the form the MCP tools return, or None if it has not been saved."""
    artifacts = read_artifacts(season, kind)
    if artifacts is None:
        return None
    report_body, predictions_body, source = artifacts
    try:
        saved = _saved(json.loads(report_body), read_predictions(predictions_body))
    except (ValueError, KeyError) as error:
        raise StoreError(f"Could not read the {season} {kind} report: {error}") from error
    return {**saved, "loaded_from": source}


def load_report(season: str, kind: str) -> dict:
    """A saved report for the app; when there is none, the same form with the reason."""
    try:
        saved, reason = read_report(season, kind), f"No {season} {kind.replace('_', '-')} report is saved."
    except StoreError as error:
        saved, reason = None, str(error)
    return saved or {"status": "unavailable", "reason": reason, "report": None, "predictions": None,
                     "by_team": []}


# --- trained models -------------------------------------------------------------------------


def model_pointer(season: str) -> str:
    return f"models/{season}.json"


def save_trained_model(season: str, model: dict) -> None:
    """Name the season's trained model package (what `trained_model` returns)."""
    store_put(model_pointer(season), json.dumps(model, indent=2).encode(), "application/json")


def trained_model(season: str) -> dict | None:
    """The season's trained model package, or None if none has been trained.

    Keys: version, run_id, training_cutoff, training, baseline_training.
    """
    body = store_get(model_pointer(season))
    if body is None:
        return None
    try:
        return json.loads(body)
    except ValueError as error:
        raise StoreError(f"Could not read {model_pointer(season)}: {error}") from error
