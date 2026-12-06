# nba-prediction-capstone-v2

Two NBA home-win models, trained once: 2025-26 (evaluated on that finished season) and 2026-27
(an MLflow package, for matchup forecasts). Exposed as MCP tools and used from a Streamlit app.

## Run

Run all commands from this directory. To set up and start everything:

```bash
aws login                     # models and reports are in S3
scripts/start_local.sh        # then open http://localhost:8501; Ctrl-C stops everything
```

To run without AWS: `NBA_MODEL_STORE=data/model-store scripts/start_local.sh`. Or step by step:

```bash
uv sync
mkdir -p data && cp ~/Downloads/all_combined-final.parquet data/   # read-only input
uv run nba-train                                 # once; --retrain trains and publishes both again
uv run nba-mcp-http                              # loads the 2026-27 model: http://127.0.0.1:8010/mcp
export OPENAI_API_KEY=... OPENAI_MODEL=...       # only "Ask" needs these
uv run streamlit run app.py --server.address localhost
```

After 2026-27 games finish and are in the source file, `uv run nba-evaluate` rebuilds that season's
backtest. It does not train. Then rebuild the files that "Ask" reads, and commit them:

```bash
uv run python -m nba_mcp.jobs.build_validation
```

This copies the saved reports' game predictions to `jobs/validation/<season>.csv`.

## What each button does

Handlers are in `app.py`. A result is saved in session state, so a rerun never repeats a request.

| Button | Handler | Calls |
|---|---|---|
| 2025–26 season report | `handle_2025_26_report` | MCP tool `get_2025_26_results`: loads the saved report |
| 2026–27 season report | `handle_2026_27_report` | MCP tool `get_2026_27_results`: loads the saved backtest |
| Predict matchup | `handle_matchup` | MCP tool `predict_matchup(home_team, away_team, game_date)`: builds the game's features, then scores it |
| Ask | `handle_question` | `agent.ask_predictions`: the LLM may call only `get_validation` and `predict_matchup` |

The tools are in `server.py`. At startup it downloads the model package if it is not already in
`NBA_STATE_DIR`, and loads it with `mlflow.pyfunc.load_model`. It does not start without a model.

| File | Purpose |
|---|---|
| `server.py` | `nba-mcp-http`: the prediction tools, pregame features and the loaded model |
| `jobs/training.py` | `nba-train` and `nba-evaluate` |
| `jobs/build_validation.py` | Exports the saved predictions to `jobs/validation/` |
| `jobs/load_cross_validation.py` | Adds the sliding-window results to the saved reports |
| `jobs/features.py` | Builds the 105 pregame features, one row per game, from the player rows |
| `modeling.py` | The notebook's model code |
| `packaging.py` | Builds, uploads and downloads the MLflow package |
| `inference.py` | Copied into the MLflow package: feature order, scaling, network |
| `report.py` | Builds, saves and loads season reports |
| `schedule.py` | Remaining games, opponents and games between two teams, for the dropdowns |
| `display.py` | Draws results on the page |

"Ask" sends your question, the conversation and the tool results, including every game of a season it
looks up, to OpenAI. To try the sample and out-of-scope questions: `uv run python scripts/check_ask.py`.

## Settings

| Variable | Default | Contents |
|---|---|---|
| `NBA_SOURCE_PATH` | `data/all_combined-final.parquet` | Finished games: one row per player per game |
| `NBA_SCHEDULE_PATH` | `data/schedule_2026_27.csv` | Written by `scripts/build_schedule.py` |
| `NBA_GAMES_PATH` | `data/games.csv` | Teams for past games (optional) |
| `NBA_MODEL_STORE` | `s3://nba-capstone-trained-models` | Model packages and reports: S3 or a local folder |
| `NBA_STATE_DIR` | `data/state` | The model's local copy and the MLflow database |
| `NBA_MCP_PORT` | 8010 | Loopback port |

## Schedule and matchups

The dropdowns offer only games still to be played, from a CSV built once from the NBA's PDF:

```bash
# Save the PDF as data/2026-27-NBA-Regular-Season-Schedule-By-Date.pdf (it is public):
# https://cdn.nba.com/manage/2026/08/2026-27-NBA-Regular-Season-Schedule-By-Date.pdf
uv run --with pdfplumber python scripts/build_schedule.py
```

The PDF is as of August 13, 2026: later changes, and games decided by NBA Cup results, are not in it.

`predict_matchup` adds the game to the source as one unplayed row and runs `build_features`, the same
function training uses. Its six health inputs are those of a game with no injury report (health 10,
low count 0, report available 0), so forecasts ignore injuries. Team form goes through the last game
in the source; the app warns when that is more than 7 days before the game.

## Notebooks

`notebooks/` has the original and one notebook per season. Place `all_combined-final.parquet` beside a
notebook to run it. To rebuild them:

```bash
uv run --with nbclient --with ipykernel python scripts/build_season_notebooks.py
```

### Sliding-window validation

Two notebooks compare training on the last 3 seasons with training on all prior seasons, over the three
seasons before each report season. They import `nba_mcp`, so they run from the repo. Then a job adds their
results (`notebooks/outputs/<season>_sliding_window.json`) to the saved reports:

```bash
uv run --with nbclient --with ipykernel jupyter-execute --inplace --timeout=900 notebooks/sliding_window_2025_26.ipynb
uv run --with nbclient --with ipykernel jupyter-execute --inplace --timeout=900 notebooks/sliding_window_2026_27.ipynb
uv run python -m nba_mcp.jobs.load_cross_validation
```

Rerun the job after `nba-evaluate` or `nba-train --retrain`: they save a new report without this section.

## Test

No API key or AWS credentials needed.

```bash
uv run pytest tests/test_integration.py           # the integration cases
uv run pytest                                     # everything
```
