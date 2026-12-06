#!/usr/bin/env bash
# Set up and start everything locally: the MCP server (which loads the model) and the app.
# Ctrl-C stops it all. Models and reports are in S3; to run without AWS:
#   NBA_MODEL_STORE=data/model-store scripts/start_local.sh
set -euo pipefail
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV
if [ -f .env ]; then set -a; source .env; set +a; fi

fail() { echo "Error: $*" >&2; exit 1; }

# --- settings ---
case "${NBA_MODEL_STORE:-s3://}" in
  s3://*) ;;
  # Separate state, so local runs never mix with models published to S3.
  *) export NBA_STATE_DIR="${NBA_STATE_DIR:-$PWD/data/state-local}" ;;
esac
export NBA_SOURCE_PATH="${NBA_SOURCE_PATH:-$PWD/data/all_combined-final.parquet}"
export NBA_GAMES_PATH="${NBA_GAMES_PATH:-$PWD/data/games.csv}"
APP_PORT="${NBA_APP_PORT:-8501}"
MCP_PORT="${NBA_MCP_PORT:-8010}"
LOGS="$PWD/data/logs"

command -v uv >/dev/null || fail "uv is not installed."
for port in "$APP_PORT" "$MCP_PORT"; do
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    fail "port $port is already in use. Is the app already running?"
  fi
done

# --- data (copied once; nothing is overwritten) ---
mkdir -p data "$LOGS"
if [ ! -f "$NBA_SOURCE_PATH" ]; then
  source="$HOME/Downloads/all_combined-final.parquet"
  [ -f "$source" ] || fail "$NBA_SOURCE_PATH not found. Set NBA_SOURCE_PATH to the player-level file."
  echo "Copying $source"
  cp "$source" "$NBA_SOURCE_PATH"
fi
if [ ! -f "$NBA_GAMES_PATH" ]; then
  for source in ../nba-prediction-capstone/data/datasets/game_features/*/games.csv; do
    if [ -f "$source" ]; then
      echo "Copying $source"
      cp "$source" "$NBA_GAMES_PATH"
    fi
  done
  [ -f "$NBA_GAMES_PATH" ] || echo "No games.csv found: 2025-26 predictions will not show teams."
fi

# --- install and train ---
echo "Installing dependencies"
uv sync --quiet
echo "Training (skipped if already done); log: $LOGS/train.log"
.venv/bin/nba-train >"$LOGS/train.log" 2>&1 ||
  { tail -5 "$LOGS/train.log" >&2; fail "training failed. For S3, check \`aws login\`."; }

# --- start ---
PIDS=()
stop_all() {
  trap - EXIT INT TERM
  echo "Stopping"
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap stop_all EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

launch() {  # launch NAME COMMAND...
  local name="$1"; shift
  "$@" >"$LOGS/$name.log" 2>&1 &
  PIDS+=($!)
}

wait_for() {  # wait_for NAME URL: any HTTP answer counts; the MCP endpoint rejects plain GETs
  local deadline=$((SECONDS + 120))
  until curl -s -o /dev/null -m 2 "$2"; do
    kill -0 "${PIDS[${#PIDS[@]}-1]}" 2>/dev/null || { tail -5 "$LOGS/$1.log" >&2; fail "$1 stopped."; }
    [ "$SECONDS" -lt "$deadline" ] || fail "$1 did not start. See $LOGS/$1.log"
    sleep 0.5
  done
  echo "Ready: $2"
}

echo "Starting servers; logs: $LOGS"
launch mcp .venv/bin/nba-mcp-http
wait_for mcp "http://127.0.0.1:$MCP_PORT/mcp"
launch app .venv/bin/streamlit run app.py --server.headless true \
  --server.address localhost --server.port "$APP_PORT"
wait_for app "http://localhost:$APP_PORT/_stcore/health"

if [ -z "${OPENAI_API_KEY:-}" ] || [ -z "${OPENAI_MODEL:-}" ]; then
  echo "Note: OPENAI_API_KEY or OPENAI_MODEL is not set, so Ask will show an error."
fi
echo
echo "Open http://localhost:$APP_PORT    (Ctrl-C stops everything)"

while true; do  # stop everything if any part exits
  for pid in "${PIDS[@]}"; do
    kill -0 "$pid" 2>/dev/null || fail "a server stopped. See $LOGS"
  done
  sleep 2
done
