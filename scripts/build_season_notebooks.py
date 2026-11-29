"""Split the original notebook into one notebook per season.

The feature cells are copied from nba_mcp/jobs/features.py and the report cells from nba_mcp/report.py,
so each notebook runs alone and calculates the same as the app. All three notebooks are rerun:
    uv run --with nbclient --with ipykernel python scripts/build_season_notebooks.py
"""

import inspect
import json
import shutil
import tempfile
from pathlib import Path

from nba_mcp import report
from nba_mcp.jobs import features, training

NOTEBOOKS = Path(__file__).parents[1] / "notebooks"
ORIGINAL = NOTEBOOKS / "nba_home_win_(3) (1).ipynb"
SECTIONS = {  # the cells that train and evaluate each season
    "2025-26": ["ac26ee6b", "cc28f8ba", "d47d49dd", "aa176ea5"],
    "2026-27": ["0c65dcce", "ea7e4876", "fd028f10", "a93b040b"],
}
SUMMARY, EXPORT, SELECT = "00ccda1d", "86b5ab4b", "86fe7d4f"

FEATURES_TEXT = """## Build the pregame features

Each player's last ten games, whichever team they were for, and each team's last ten games become one
row per game. Every input stops before that game's tipoff, so its own box score is only used as
history for later games."""
REPORT_TEXT = """## Season report

The report counts each game's actual outcome against the pick at 0.5. Rows of the confusion matrix
are actual outcomes and columns are predicted outcomes. The same calculation feeds the app."""

REPORT_CODE = '''splits, picks = splits_{year}, picks_{year}
baseline_row, network_row = scores_{year}
report = build_report(
    season="{season}", run_id="notebook", model_version="notebook",
    training_cutoff=str(splits["validation"].game_date.max().date()),
    evaluation_type="{kind}",
    training=training_metrics(network_row, splits),
    baseline_training=training_metrics(baseline_row, splits),
    predictions=picks,
    unavailable_reason="No {season} games in this file, so there are no held-out outcomes to score.",
)
report["predictions"] = {{"file": "evaluation_predictions.csv", "games": len(picks)}}
(OUTPUT_DIR / "report.json").write_text(json.dumps(report, indent=2))

print(f"Full training accuracy: {{report['training']['full_training_accuracy']:.2%}}")
print(f"Internal validation accuracy: {{report['training']['validation_accuracy']:.2%}}")
if report["status"] == "available":
    print(f"Season accuracy: {{report['accuracy']:.2%}} ({{report['correct']}} of {{report['games_scored']}})")
    display(pd.DataFrame(report["classification_report"]))
    matrix = report["confusion_matrix"]
    display(pd.DataFrame(
        matrix["counts"],
        index=[f"Actual: {{label}}" for label in matrix["labels"]],
        columns=[f"Predicted: {{label}}" for label in matrix["labels"]],
    ))
else:
    print(f"Held-out metrics, classification report and confusion matrix are unavailable. {{report['unavailable_reason']}}")'''


def functions() -> str:
    """The report functions, exactly as the app uses them."""
    parts = ["import json", f"CLASS_LABELS = {json.dumps(report.CLASS_LABELS)}"]
    parts += [inspect.getsource(f) for f in (
        report.confusion_matrix, report.classification_rows, report.build_report,
        report.training_metrics)]
    return "\n\n\n".join(part.strip("\n") for part in parts)


def cell(kind: str, cell_id: str, source: str) -> dict:
    extra = {"outputs": [], "execution_count": None} if kind == "code" else {}
    return {"cell_type": kind, "id": cell_id, "metadata": {"id": cell_id},
            "source": source.splitlines(keepends=True), **extra}


def replace(target: dict, *pairs: tuple[str, str]) -> None:
    source = "".join(target["source"])
    for old, new in pairs:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    target["source"] = source.splitlines(keepends=True)


def build(season: str) -> dict:
    year, slug = season[:4], season.replace("-", "_")
    other = next(s for s in SECTIONS if s != season)
    notebook = json.loads(ORIGINAL.read_text())
    notebook["cells"] = [c for c in notebook["cells"] if c["id"] not in SECTIONS[other]]
    cells = {c["id"]: c for c in notebook["cells"]}
    replace(cells[SUMMARY], ("scores_2025 + scores_2026", f"scores_{year}"))
    replace(cells[EXPORT],
            ("pd.concat([picks_2025, picks_2026], ignore_index=True)",
             f"pd.concat([picks_{year}], ignore_index=True)"),
            ('predictions.to_csv("evaluation_predictions.csv", index=False)',
             f'OUTPUT_DIR = Path("outputs/{slug}")\nOUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n'
             'predictions.to_csv(OUTPUT_DIR / "evaluation_predictions.csv", index=False)'),
            ("to evaluation_predictions.csv", "to {OUTPUT_DIR / 'evaluation_predictions.csv'}"))
    kind = "held_out" if season == "2025-26" else "backtest"
    notebook["cells"] += [
        cell("markdown", f"report-text-{year}", REPORT_TEXT),
        cell("code", f"report-code-{year}", functions()),
        cell("code", f"report-show-{year}", REPORT_CODE.format(year=year, season=season, kind=kind)),
    ]
    return notebook


def add_features(notebook: dict) -> None:
    """Put the app's feature code in the original, replacing any earlier copy of it."""
    code = Path(features.__file__).read_text()
    code = code[code.index("GAME_DETAILS = "):]
    cells = [c for c in notebook["cells"] if not c["id"].startswith("features-")]
    at = next(i for i, c in enumerate(cells) if c["id"] == SELECT)
    cells[at:at] = [
        cell("markdown", "features-text", FEATURES_TEXT),
        cell("code", "features-code", code),
        cell("code", "features-build", "raw_games = build_features(players)\n"
             'print(f"{len(raw_games):,} games, one row each, from {len(players):,} player rows.")'),
    ]
    notebook["cells"] = cells


def run(notebook: dict) -> dict:
    """Run every cell, so all the outputs come from the same file and machine."""
    import nbformat
    from nbclient import NotebookClient

    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(training.source_path(), Path(folder, training.SOURCE_NAME))
        done = nbformat.reads(json.dumps(notebook), 4)
        NotebookClient(done, timeout=900, resources={"metadata": {"path": folder}}).execute()
    for target in done["cells"]:
        target["metadata"].pop("execution", None)
    return done


def save(notebook: dict, path: Path) -> None:
    path.write_text(json.dumps(run(notebook), indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    original = json.loads(ORIGINAL.read_text())
    add_features(original)
    ORIGINAL.write_text(json.dumps(original, indent=1, ensure_ascii=False) + "\n")
    for season in SECTIONS:
        save(build(season), NOTEBOOKS / f"nba_home_win_{season.replace('-', '_')}.ipynb")
    save(original, ORIGINAL)
