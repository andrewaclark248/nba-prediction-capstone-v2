"""The page's buttons, driving the real app.py, and the matchup tool with a real model package.

Real: app, agent, MCP client, HTTP transport, MCP server process and the MLflow package it loads.
Stubbed: the OpenAI client class. Needs no AWS, key or training.
"""

import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import httpx2
import numpy as np
import openai
import pandas as pd
import pytest
import streamlit as st
import torch
from source_rows import player_rows
from streamlit.testing.v1 import AppTest

from nba_mcp import agent, packaging, report, server
from nba_mcp.jobs import training
from nba_mcp.modeling import PREGAME_FEATURES, build_model

APP = Path(__file__).parents[1] / "app.py"
TRAINING = {"full_training_accuracy": 0.65, "validation_accuracy": 0.60,
            "training_games": 100, "validation_games": 15}
BASELINE_TRAINING = {**TRAINING, "full_training_accuracy": 0.56, "validation_accuracy": 0.55}
VERSION = "2026-27-test"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def data(tmp_path, monkeypatch):
    """Point every path at an empty folder and every port at a free one."""
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    paths = {
        "NBA_STATE_DIR": "state", "NBA_SOURCE_PATH": "players.parquet",
        "NBA_GAMES_PATH": "past.csv", "NBA_SCHEDULE_PATH": "schedule.csv", "NBA_MODEL_STORE": "models",
    }
    for name, value in paths.items():
        monkeypatch.setenv(name, str(tmp_path / value))
    monkeypatch.setenv("NBA_MCP_PORT", str(free_port()))
    return tmp_path


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    """A small package: p(home) = sigmoid(first feature / 10), when it is not negative."""
    network = build_model(len(PREGAME_FEATURES))
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        for layer in (0, 2, 4):  # carry the first feature through each linear layer
            network[layer].weight[0, 0] = 1.0
    path, count = tmp_path_factory.mktemp("package") / "model", len(PREGAME_FEATURES)
    packaging.build_package(path, network, np.zeros(count), np.full(count, 10.0),
                            {"model_version": VERSION, "home_win_rate": 0.56})
    return path


@pytest.fixture
def stored_model(data, package):
    """The package in the model store, named in models/2026-27.json."""
    packaging.publish(package, f"2026-27/{VERSION}")
    report.save_trained_model("2026-27", MODEL)
    return data


@pytest.fixture
def mcp_server(stored_model):
    """The real MCP server process on a free loopback port."""
    process = subprocess.Popen(
        [sys.executable, "-c", "from nba_mcp.server import main_http; main_http()"], env=os.environ.copy())
    url = f"http://127.0.0.1:{os.environ['NBA_MCP_PORT']}/mcp"
    deadline = time.time() + 30
    while True:
        try:
            httpx.get(url, timeout=1)
            break
        except httpx.HTTPError:
            assert process.poll() is None and time.time() < deadline, "MCP server did not start"
            time.sleep(0.1)
    yield
    process.terminate()
    process.wait(10)


@pytest.fixture
def requests_made(monkeypatch):
    """Every request the page makes, in order. The real functions still run."""
    made, call_tool, ask = [], agent.call_prediction_tool, agent.ask_predictions

    def call_prediction_tool(name, arguments=None):
        made.append((name, arguments))
        return call_tool(name, arguments)

    def ask_predictions(question, history):
        made.append(("ask", question))
        return ask(question, history)

    monkeypatch.setattr(agent, "call_prediction_tool", call_prediction_tool)
    monkeypatch.setattr(agent, "ask_predictions", ask_predictions)
    return made


@pytest.fixture
def app(mcp_server, requests_made):
    return AppTest.from_file(APP, default_timeout=60).run()


def rerun_every_way(app):
    """Rerun the page and type: neither may make a request."""
    app.run()
    app.text_area(key="question").set_value("not sent").run()
    assert not app.exception


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception
    return app


def metric(app):
    return {m.label: m.value for m in app.metric}


def text(app):
    return " ".join(e.value for kind in ("markdown", "subheader", "warning", "info", "error", "caption")
                    for e in app.get(kind))


def table(app, heading):
    """The rendered table whose first column label or index matches."""
    return next(t.value for t in app.table if heading in (t.value.index.name, *t.value.columns))


def game_table(games, season):
    frame = pd.DataFrame(games, columns=["game_id", "home_win", "p_home_network"])
    frame = frame.assign(game_date="2026-01-01", season=season, home_team="BOS", away_team="DET",
                         p_home_baseline=0.56, model_version=VERSION)
    return report.with_picks(frame)


MODEL = {"version": VERSION, "run_id": "run-1", "training_cutoff": "2026-04-12",
         "training": TRAINING, "baseline_training": BASELINE_TRAINING}


def seed_report(season, kind, predictions, reason=None):
    report.save_report(report.build_report(
        season=season, run_id="run-1", model_version=VERSION, training_cutoff="2025-04-13",
        evaluation_type=kind, training=TRAINING, baseline_training=BASELINE_TRAINING,
        predictions=predictions, unavailable_reason=reason), predictions)


def seed_backtest(monkeypatch, probabilities=()):
    """Run the real evaluation, leaving out the MLflow run and the model call."""
    monkeypatch.setattr(training, "set_tracking", lambda: None)
    monkeypatch.setattr(training.mlflow, "MlflowClient", MagicMock)
    monkeypatch.setattr(training.packaging, "download", lambda *_: None)
    monkeypatch.setattr(training.packaging, "load_predictor", lambda _: lambda games: pd.DataFrame(
        {"home_win_probability": probabilities, "baseline_probability": 0.56}))
    training.evaluate_2026_27(training.load_games(), MODEL)


LAST_SEASON = ("0022500001", "2025-10-21", "2025-26", 1)


def seed_2025_26():
    # actual classes [0, 0, 1, 1]; predicted classes [0, 1, 1, 1]
    seed_report("2025-26", "held_out", game_table(
        [("0022500001", 0, 0.30), ("0022500002", 0, 0.70),
         ("0022500003", 1, 0.80), ("0022500004", 1, 0.50)], "2025-26"))


def write_schedule(path, games):
    pd.DataFrame(games, columns=["game_id", "game_date", "tipoff_utc", "home_tricode", "away_tricode"]
                 ).assign(season="2026-27", arena_name="Test Arena").to_csv(path, index=False)


# --- 2025-26 report -----------------------------------------------------------------------


def test_1_2025_26_report_success(app, requests_made):
    seed_2025_26()
    click(app, "2025–26 season report")
    rerun_every_way(app)  # the report stays on screen, with no second request
    assert requests_made == [("get_2025_26_results", None)]

    assert metric(app)["Training accuracy"] == "65.00%"
    assert metric(app)["2025–26 regular-season accuracy"] == "75.00%"
    assert metric(app)["Correct picks"] == "3" and metric(app)["Games scored"] == "4"
    assert metric(app)["Always-pick-home baseline"] == "50.00%"

    games = app.dataframe[0].value
    assert list(games["game_id"]) == ["0022500001", "0022500002", "0022500003", "0022500004"]
    assert list(games["p_home_network"]) == [0.30, 0.70, 0.80, 0.50]

    per_class = table(app, "Precision")
    assert per_class.loc["Away win"].astype(str).to_list() == ["1.0000", "0.5000", "0.6667", "2"]
    assert per_class.loc["Home win"].astype(str).to_list() == ["0.6667", "1.0000", "0.8000", "2"]

    matrix = table(app, "Predicted: Away win")
    assert list(matrix.index) == ["Actual: Away win", "Actual: Home win"]
    assert list(matrix.columns) == ["Predicted: Away win", "Predicted: Home win"]
    assert matrix.to_numpy().tolist() == [[1, 1], [0, 2]]


def test_2_2025_26_report_failure(app, data):
    seed_2025_26()
    click(app, "2025–26 season report")
    assert app.dataframe
    shutil.rmtree(data / "models" / "reports" / "2025-26")
    click(app, "2025–26 season report")

    assert "The 2025–26 report is unavailable." in text(app)
    assert not app.metric and not app.table and not app.dataframe


# --- 2026-27 report -----------------------------------------------------------------------


def test_3_2026_27_report_success(app, data, requests_made):
    ids = ["0022600001", "0022600002", "0022600003"]
    seed_report("2026-27", "backtest", game_table(list(zip(ids, [1, 0, 0], [0.7, 0.2, 0.6], strict=True)),
                                                  "2026-27"))
    click(app, "2026–27 season report")
    rerun_every_way(app)
    assert requests_made == [("get_2026_27_results", None)]
    assert set(agent.call_prediction_tool("get_2026_27_results")) == {"season", "backtest"}

    assert metric(app)["2026–27 season-to-date accuracy"] == "66.67%"
    assert metric(app)["Correct picks"] == "2" and metric(app)["Games scored"] == "3"
    [games] = (d.value for d in app.dataframe)
    assert list(games["game_id"]) == ids and list(games["p_home_network"]) == [0.7, 0.2, 0.6]

    assert table(app, "Predicted: Away win").to_numpy().tolist() == [[1, 1], [0, 1]]
    per_class = table(app, "Precision")
    assert per_class.loc["Away win"].astype(str).to_list() == ["1.0000", "0.5000", "0.6667", "2"]
    assert per_class.loc["Home win"].astype(str).to_list() == ["0.5000", "1.0000", "0.6667", "1"]


def test_4_2026_27_report_failure(app, data):
    seed_report("2026-27", "backtest", game_table([], "2026-27"), "No 2026-27 games have finished.")
    click(app, "2026–27 season report")

    assert metric(app)["Training accuracy"] == "65.00%"
    assert "2026–27 season-to-date accuracy" not in metric(app)
    assert "2026–27 season-to-date accuracy is unavailable. No 2026-27 games have finished." in text(app)
    assert not app.table and not app.dataframe


def test_evaluating_leaves_the_season_reports_alone(data, monkeypatch):
    """Only the season notebooks publish reports; nba-evaluate logs to MLflow."""
    player_rows([LAST_SEASON, ("0022600001", "2026-10-21", "2026-27", 1)]).to_parquet(data / "players.parquet")
    seed_backtest(monkeypatch, [0.7])
    assert report.read_report("2026-27", "backtest") is None
    assert not (data / "models" / "reports").exists()


GROUP = {"games": 4, "first_game_date": "2025-10-21", "latest_game_date": "2026-04-12", "correct": 3,
         "accuracy": 0.75, "log_loss": 0.5, "brier": 0.2, "home_win_rate": 0.5,
         "confusion_matrix": {"labels": report.CLASS_LABELS, "rows": "Actual", "columns": "Predicted",
                              "counts": [[1, 1], [0, 2]]},
         "classification_report": report.classification_rows([[1, 1], [0, 2]])}


def test_training_and_evaluation_are_shown_with_their_own_matrices(data):
    table_ = game_table([("0022500001", 0, 0.30), ("0022500002", 0, 0.70),
                         ("0022500003", 1, 0.80), ("0022500004", 1, 0.50)], "2025-26")
    built = report.build_report(
        season="2025-26", run_id="run-1", model_version=VERSION, training_cutoff="2025-04-13",
        evaluation_type="held_out", training=TRAINING, baseline_training=BASELINE_TRAINING,
        predictions=table_)
    built |= {"first_game_date": "2025-10-21", "latest_game_date": "2026-04-12",
              "splits": {"training": {**GROUP, "games": 10, "correct": 6, "accuracy": 0.6,
                                      "first_game_date": "2015-10-27", "latest_game_date": "2025-04-13",
                                      "home_win_rate": 0.56,
                                      "confusion_matrix": {**GROUP["confusion_matrix"],
                                                           "counts": [[2, 3], [1, 4]]}},
                         "evaluation": GROUP},
              "source": {"notebook": "notebooks/nba_win_prediction_2025_26.ipynb", "feature_count": 91,
                         "epochs": 8}}
    report.save_report(built, table_)
    script = """
from nba_mcp import report
from nba_mcp.display import show_2025_26
show_2025_26({"held_out": report.load_report("2025-26", "held_out")})
"""
    app = AppTest.from_string(script).run()
    assert not app.exception
    groups = table(app, "Dates")
    assert list(groups.index) == ["Training", "Regular-season evaluation"]
    assert groups.loc["Training"].to_list() == ["2015-10-27 to 2025-04-13", "10", "6", "60.00%", "56.00%",
                                                "0.5000", "0.2000"]
    assert groups.loc["Regular-season evaluation", "Always pick home"] == "50.00%"
    matrices = [t.value for t in app.table if "Predicted: Away win" in t.value.columns]
    assert [m.to_numpy().tolist() for m in matrices] == [[[2, 3], [1, 4]], [[1, 1], [0, 2]]]
    assert sum("classification report" in m.value for m in app.markdown) == 2
    assert {m.label: m.value for m in app.metric} == {
        "2025–26 regular-season accuracy": "75.00%", "Correct picks": "3", "Games scored": "4",
        "Always-pick-home baseline": "50.00%"}
    assert "2025-10-21 through 2026-04-12" in text(app) and "fixed 8 epochs" in text(app)
    assert "alidation" not in " ".join(str(t.value.index.name) + " ".join(t.value.index.astype(str))
                                       for t in app.table)


# --- Predict matchup ----------------------------------------------------------------------


def choose(app, first, second):
    app.selectbox(key="team_1").select(first).run()
    app.selectbox(key="team_2").select(second).run()
    assert not app.exception


def days(count):
    return datetime.now(UTC) + timedelta(days=count)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def button(app, label="Predict matchup"):
    return next(b for b in app.button if b.label == label)


# BOS beat DET in nine of the last ten games, so the package's first feature (diff_win_pct_l10) is
# 0.8 with BOS at home and -0.8, which the small network treats as 0, with DET at home.
LAST_TEN = [(f"00225{n:05d}", f"2026-03-{n:02d}", "2025-26", int(n != 1)) for n in range(1, 11)]
BOS_HOME, DET_HOME = sigmoid(0.8 / 10), 0.5


@pytest.fixture
def matchups(data):
    """Four games to come, one already played, and the players' history."""
    player_rows(LAST_TEN).to_parquet(data / "players.parquet")
    soon, sooner, later, past = days(5), days(2), days(30), days(-5)
    write_schedule(data / "schedule.csv", [(g, t.date(), t.isoformat(), home, away) for g, t, home, away in (
        ("0022600900", later, "DET", "BOS"), ("0022600100", soon, "BOS", "DET"),
        ("0022600050", sooner, "BOS", "NYK"), ("0022600060", sooner, "DET", "MIA"),
        ("0022600010", past, "BOS", "UTA"))])
    return soon, later


@pytest.fixture
def ready(matchups, app):
    """The page, opened once the schedule is there (st.cache_data is shared between tests)."""
    st.cache_data.clear()
    return app.run()


def test_5_matchup_success(ready, matchups, requests_made):
    app, (soon, later) = ready, matchups
    choose(app, "DET", "BOS")
    assert not app.metric and not requests_made  # a dropdown predicts nothing
    assert [o.split(" · ")[1] for o in app.selectbox(key="game").options] == ["DET @ BOS", "BOS @ DET"]
    assert app.selectbox(key="game").options[0] == f"{soon:%b} {soon.day} · DET @ BOS"
    click(app, "Predict matchup")

    def assert_shown():
        assert metric(app) == {"Boston Celtics (home) win probability": f"{BOS_HOME:.0%}",
                               "Detroit Pistons (away) win probability": f"{1 - BOS_HOME:.0%}"}

    assert_shown()
    assert str(soon.date()) in text(app) and f"Model {VERSION}" in text(app)
    assert "**Home:** Boston Celtics" in text(app) and "**Away:** Detroit Pistons" in text(app)
    assert ("Team form is based on games through 2026-03-10. "
            "Refresh all_combined for an up-to-date prediction.") in text(app)
    app.run()
    choose(app, "BOS", "NYK")
    app.text_area(key="question").set_value("not sent").run()
    assert_shown()
    assert requests_made == [("predict_matchup", {
        "home_team": "BOS", "away_team": "DET", "game_date": str(soon.date())})]

    choose(app, "DET", "BOS")
    app.selectbox(key="game").select("0022600900").run()  # the later game, with DET at home
    click(app, "Predict matchup")
    assert requests_made[-1] == ("predict_matchup", {
        "home_team": "DET", "away_team": "BOS", "game_date": str(later.date())})
    assert metric(app)["Detroit Pistons (home) win probability"] == f"{DET_HOME:.0%}"


def test_dropdowns_offer_only_scheduled_games(ready):
    app = ready
    names = {"BOS": "Boston Celtics", "DET": "Detroit Pistons", "MIA": "Miami Heat", "NYK": "New York Knicks"}
    assert app.selectbox(key="team_1").options == list(names.values())  # UTA has no game left
    choose(app, "DET", "MIA")
    assert app.selectbox(key="team_2").options == [names["BOS"], names["MIA"]]
    app.selectbox(key="team_1").select("NYK").run()
    assert app.selectbox(key="team_2").options == [names["BOS"]]
    assert app.selectbox(key="team_2").value == "BOS"  # MIA is no longer an opponent
    assert app.selectbox(key="game").value == "0022600050"
    assert not button(app).disabled


def test_no_remaining_games_disables_the_button(app, data):
    write_schedule(data / "schedule.csv", [("0022600010", days(-5).date(), days(-5).isoformat(), "BOS", "DET")])
    st.cache_data.clear()
    app.run()
    assert not app.exception and button(app).disabled


def test_missing_schedule_file(app, data):
    st.cache_data.clear()
    app.run()
    assert [e.value for e in app.error] == ["Run scripts/build_schedule.py to create the schedule."]
    assert button(app).disabled


def test_6_matchup_failure(ready, data, requests_made):
    app = ready
    (data / "players.parquet").unlink()
    choose(app, "DET", "BOS")
    click(app, "Predict matchup")
    [error] = app.error
    assert "players.parquet" in error.value and not app.metric


def test_matchup_tool(matchups, stored_model, monkeypatch):
    server.load_players.cache_clear()
    model = server.mlflow.pyfunc.load_model(str(server.fetch_model()))
    monkeypatch.setattr(server, "MODEL", model)
    reads, read_parquet = [], server.pd.read_parquet
    monkeypatch.setattr(server.pd, "read_parquet", lambda path: reads.append(path) or read_parquet(path))
    result = server.predict_matchup("BOS", "DET", "2026-03-12")
    inputs = result.pop("inputs")
    assert list(inputs) == PREGAME_FEATURES and inputs["diff_win_pct_l10"] == 0.8
    assert result.pop("home_win_probability") == pytest.approx(BOS_HOME, abs=1e-6)
    assert result == {"home_team": "BOS", "away_team": "DET", "game_date": "2026-03-12",
                      "model_version": VERSION, "last_data_date": "2026-03-10"}
    server.predict_matchup("DET", "BOS", "2026-11-12")
    assert len(reads) == 1  # the source is read once per process
    for pair in (("BOS", "BOS"), ("BOS", "XXX")):
        with pytest.raises(ValueError, match="two different team codes"):
            server.predict_matchup(*pair, "2026-03-12")
    server.load_players.cache_clear()


@pytest.mark.parametrize("game_date, warned", [("2026-03-17", False), ("2026-03-18", True)])
def test_form_more_than_a_week_old_is_warned_about(game_date, warned):
    script = f"""
from nba_mcp.display import show_matchup
show_matchup({{"home_team": "BOS", "away_team": "DET", "game_date": "{game_date}",
              "home_win_probability": 0.6, "model_version": "v", "last_data_date": "2026-03-10"}})
"""
    assert bool(AppTest.from_string(script).run().warning) == warned


def test_model_download(stored_model, monkeypatch):
    path = server.fetch_model()
    assert path == stored_model / "state" / "model" and (path / "MLmodel").is_file()

    (path / "marker").touch()
    server.fetch_model()
    assert (path / "marker").is_file()  # same version: not downloaded again
    spec = path / "artifacts" / "spec.json"
    spec.write_text(json.dumps({**json.loads(spec.read_text()), "model_version": "older"}))
    server.fetch_model()
    assert not (path / "marker").exists() and json.loads(spec.read_text())["model_version"] == VERSION

    def unreachable(_):
        raise report.StoreError("store is down")

    monkeypatch.setattr(report, "trained_model", unreachable)
    assert server.fetch_model() == path  # the local copy still works
    shutil.rmtree(path)
    with pytest.raises(SystemExit, match="store is down"):
        server.fetch_model()


# --- Ask ----------------------------------------------------------------------------------


@pytest.fixture
def openai_client(monkeypatch):
    """Replace the OpenAI client class; `steps` are replies or errors, `requests` is what it got."""
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_MODEL", "test")
    double = SimpleNamespace(steps=[], requests=[])

    async def create(**request):
        double.requests.append({**request, "input": list(request["input"])})
        step = double.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        calls = [SimpleNamespace(type="function_call", call_id=i, name=n, arguments=a) for i, n, a in step[1]]
        return SimpleNamespace(output=calls, output_text=step[0], status="completed")

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr("nba_mcp.llm.AsyncOpenAI", lambda **_: client)
    return double


def test_7_ask_success(app, openai_client, requests_made):
    assert [c.value for c in app.code] == agent.SAMPLE_QUESTIONS
    question = "Is the new model doing better than the frozen one so far?"
    openai_client.steps += [
        ("", [("call_a", "get_validation", '{"season": "2025-26"}'),
              ("call_b", "get_validation", '{"season": "2026-27"}')]),
        ("856 of 1,230 last season; 215 of 329 so far this season.", []),
    ]
    app.text_area(key="question").set_value(question).run()
    assert openai_client.requests == []  # typing sends nothing
    click(app, "Ask")
    rerun_every_way(app)
    assert requests_made == [("ask", question)]

    first, second = openai_client.requests
    assert {"role": "user", "content": question} in first["input"]
    assert {t["name"] for t in first["tools"]} == {"get_validation", "predict_matchup"}
    outputs = {i["call_id"]: json.loads(i["output"]) for i in second["input"]
               if isinstance(i, dict) and i.get("type") == "function_call_output"}
    assert set(outputs) == {"call_a", "call_b"}
    assert outputs["call_a"]["summary"]["correct"] == 856
    assert outputs["call_b"]["summary"]["correct"] == 215
    assert "856 of 1,230 last season; 215 of 329 so far this season." in text(app)


def test_8_ask_failure(app, openai_client):
    question = "Which team does the model read best?"
    openai_client.steps.append(openai.APITimeoutError(request=httpx2.Request("POST", "http://openai.test")))
    app.text_area(key="question").set_value(question)
    click(app, "Ask")

    assert len(openai_client.requests) == 1
    [error] = app.error
    assert "timed out" in error.value
    assert app.text_area(key="question").value == question
    assert "Answer" not in [s.value for s in app.subheader]
    assert not app.metric and not app.dataframe
