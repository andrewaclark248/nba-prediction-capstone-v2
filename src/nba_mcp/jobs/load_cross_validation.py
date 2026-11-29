"""Add the sliding-window notebooks' results to the saved season reports.

    uv run python -m nba_mcp.jobs.load_cross_validation

Adds only `cross_validation` to each report. Rerun it after `nba-evaluate` or `nba-train --retrain`:
they save a new report without it.
"""

import json
import math
import sys

import boto3

from nba_mcp import report
from nba_mcp.schedule import REPO_ROOT

REPORTS = {"2025-26": "held_out", "2026-27": "backtest"}
SCHEMES = ("sliding", "all_prior")
METRICS = ("accuracy", "log_loss", "brier")
FOLD_FIELDS = {"scheme", "validation_season", "train_seasons", "train_games", "val_games", *METRICS,
               "home_court_baseline_accuracy"}
FIRST_SEASON = 2015


def name(year: int) -> str:
    return f"{year}-{(year + 1) % 100:02d}"


def expected_folds(season: str) -> dict:
    """(scheme, validation season) -> training seasons."""
    report_year = int(season[:4])
    return {(scheme, name(year)): [name(y) for y in range(year - 3 if scheme == "sliding" else FIRST_SEASON, year)]
            for year in range(report_year - 3, report_year) for scheme in SCHEMES}


def read_results(season: str) -> dict:
    """One notebook's results, checked."""
    slug = season.replace("-", "_")
    path = REPO_ROOT / "notebooks" / "outputs" / f"{season}_sliding_window.json"
    if not path.is_file():
        sys.exit(f"{path.name} not found. Run notebooks/sliding_window_{slug}.ipynb first.")
    results = json.loads(path.read_text())

    def check(ok: bool, problem: str) -> None:
        if not ok:
            sys.exit(f"{path.name}: {problem}. Rerun notebooks/sliding_window_{slug}.ipynb.")

    check(results.get("schema_version") == 1 and results.get("report_season") == season,
          "unexpected schema_version or report_season")
    folds = results["folds"]
    check(all(set(fold) == FOLD_FIELDS for fold in folds), "a fold has missing or unexpected fields")
    found = {(fold["scheme"], fold["validation_season"]): fold["train_seasons"] for fold in folds}
    check(len(found) == len(folds) and found == expected_folds(season), "unexpected folds or training seasons")
    for fold in folds:
        check(fold["train_games"] > 0 and fold["val_games"] > 0, "a fold has no games")
        check(all(math.isfinite(fold[m]) for m in METRICS), "a fold has a missing metric")
        check(all(0 <= fold[m] <= 1 for m in ("accuracy", "brier", "home_court_baseline_accuracy")),
              "a fold has an accuracy or Brier score outside 0 to 1")
    for scheme in SCHEMES:
        rows, summary = [f for f in folds if f["scheme"] == scheme], results["summary"][scheme]
        check(summary["folds"] == len(rows), "the summary's fold count is wrong")
        for metric in METRICS:
            mean = sum(f[metric] for f in rows) / len(rows)
            std = math.sqrt(sum((f[metric] - mean) ** 2 for f in rows) / (len(rows) - 1))
            check(math.isclose(summary[metric]["mean"], mean, abs_tol=1e-9)
                  and math.isclose(summary[metric]["std"], std, abs_tol=1e-9), f"the {metric} summary is wrong")
    return results


def add_to_report(season: str, results: dict) -> None:
    """Save the report again with `cross_validation`; every other field keeps its value."""
    saved = report.read_report(season, REPORTS[season])
    if saved is None:
        sys.exit(f"No {season} report is saved in {report.model_store()}.")
    saved["report"]["cross_validation"] = results
    body = json.dumps(saved).encode()
    store, path = report.model_store(), f"reports/{season}/{REPORTS[season]}.json"
    if store.startswith("s3://"):
        boto3.client("s3").put_object(**report._s3(store, path), Body=body, ContentType="application/json")
    else:
        report._file(store, path).write_bytes(body)
    print(f"{season}: added cross_validation to {path} in {store}")


def main() -> None:
    results = {season: read_results(season) for season in REPORTS}  # check both before saving either
    for season in REPORTS:
        add_to_report(season, results[season])


if __name__ == "__main__":
    main()
