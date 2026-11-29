# nba-prediction-capstone-v2

Type a question such as "How accurate was my model in 2025-26?". The agent lets an LLM
choose an MCP tool, runs it against your saved predictions, and answers from the result.

## Run

Run all commands from this directory.

```bash
uv sync
export OPENAI_API_KEY=...     # required
export OPENAI_MODEL=...       # required: a Responses API model with function calling
uv run nba-agent              # starts the MCP server itself; 'exit' to quit
```

| Variable | Required | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | yes | Provider credential (not passed to the MCP server) |
| `OPENAI_MODEL` | yes | Model name |
| `NBA_EXPERIMENTS_DIR` | no | Experiments folder; default `data/experiments` |

Your messages and tool results are sent to OpenAI. Tool calls and results are printed
to stderr so you can trace each answer.

## Browser UI

```bash
uv run streamlit run app.py
```

It needs the same variables as `nba-agent`. The dropdowns list what is in the experiments
folder; the current selection is sent with each question. Streamlit listens on all network
interfaces by default, so add `--server.address localhost` to keep it on this machine.

## Call path

`app.py` (browser) and `nba-agent` (terminal) both go through `Agent.ask` in `agent.py`:

`agent.py` (loop, history, MCP client) → `llm.py` (OpenAI) → `agent.py` → `server.py`
(MCP tool) → `predictions.py` (read CSV) → `evaluation.py` (score) → back to `agent.py`.

## Test

No API key needed.

```bash
uv run pytest --ignore=tests/test_evaluation.py   # wiring: UI, agent, LLM client, discovery
uv run pytest tests/test_evaluation.py            # scoring: red until evaluate_season is written
```

## Data

The server reads `<experiments folder>/<experiment_id>/evaluation_predictions.csv`
(`data/` is git-ignored). Required columns: `season`, `game_id`, `home_win`,
`p_home_network`; extra columns are ignored.

## Optional: use the same server from Claude Code

```bash
claude mcp add --transport stdio --scope local nba-prediction -- uv run --directory "$PWD" nba-mcp
claude mcp get nba-prediction
```

To use another experiments folder, add `-e NBA_EXPERIMENTS_DIR=/path` after `nba-prediction`.
