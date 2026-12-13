"""Run the two season notebooks from fresh kernels and keep their outputs for publishing.

    uv run --with nbclient python scripts/run_season_notebooks.py [--kernel K] [--update-notebooks]

Each notebook is copied, unchanged, into data/notebook-runs/<UTC time>/ beside a link to the
source Parquet file, then executed there; its outputs/<season>/ has report.json,
evaluation_predictions.csv and training_predictions.csv. With --update-notebooks the executed
copies, outputs included, also replace the notebooks in notebooks/ once both have run.
Then run `uv run python -m nba_mcp.jobs.publish_reports <run folder>`.
"""

import argparse
import os
from datetime import UTC, datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from nba_mcp.jobs import training

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = ["nba_win_prediction_2025_26.ipynb", "nba_win_prediction_2026_27.ipynb"]

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", default=None, help="kernel name (default: the notebook's own)")
    parser.add_argument("--update-notebooks", action="store_true",
                        help="copy the executed notebooks back to notebooks/ when both succeed")
    parser.add_argument("--source", default=os.environ.get(
        "NBA_SOURCE_PATH", str(REPO / "data" / training.SOURCE_NAME)))
    args = parser.parse_args()

    run = REPO / "data" / "notebook-runs" / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    run.mkdir(parents=True)
    (run / training.SOURCE_NAME).symlink_to(Path(args.source).resolve())
    for name in NOTEBOOKS:
        notebook = nbformat.read(REPO / "notebooks" / name, as_version=4)
        kernel = args.kernel or notebook.metadata["kernelspec"]["name"]
        print(f"Running {name} with kernel {kernel} in {run}", flush=True)
        client = NotebookClient(notebook, timeout=1800, kernel_name=kernel,
                                resources={"metadata": {"path": str(run)}})
        try:
            client.execute()
        finally:
            nbformat.write(notebook, run / name)  # kept with outputs, also on failure
        print(f"Finished {name}", flush=True)
    if args.update_notebooks:
        for name in NOTEBOOKS:
            (REPO / "notebooks" / name).write_bytes((run / name).read_bytes())
            print(f"Updated notebooks/{name} with its outputs")
    print(run)


if __name__ == "__main__":
    main()
