"""The Streamlit page with a mocked agent: what is sent, and how many times."""

import threading
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from nba_mcp.llm import LLMError

APP = Path(__file__).parents[1] / "app.py"
QUESTION = "How accurate was the model that season?"


@pytest.fixture
def experiments(tmp_path, monkeypatch):
    for name, seasons in {"exp-a": ["2024-25"], "exp-b": ["2024-25", "2025-26"]}.items():
        rows = [f"{s},00{i},1,0.9" for i, s in enumerate(seasons)]
        (tmp_path / name).mkdir()
        (tmp_path / name / "evaluation_predictions.csv").write_text(
            "\n".join(["season,game_id,home_win,p_home_network", *rows])
        )
    monkeypatch.setenv("NBA_EXPERIMENTS_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def calls(monkeypatch):
    """Replace the agent; record each call as (question, experiment_id, season, history)."""
    calls = []

    def fake_ask_once(question, experiment_id, season, history):
        calls.append((question, experiment_id, season, history))
        return f"answer {len(calls)}", [*history, question]

    monkeypatch.setattr("nba_mcp.agent.ask_once", fake_ask_once)
    return calls


def open_app():
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert not app.exception
    return app


def ask(app, text):
    app.chat_input[0].set_value(text).run()
    assert not app.exception


def shown(app):
    return [(m.name, m.markdown[0].value) for m in app.chat_message]


def test_dropdowns_list_experiments_and_their_seasons(experiments, calls):
    app = open_app()
    experiment, season = app.selectbox
    assert (experiment.options, experiment.value) == (["exp-b", "exp-a"], "exp-b")
    assert (season.options, season.value) == (["2025-26", "2024-25"], "2025-26")

    experiment.select("exp-a").run()
    assert app.selectbox[1].options == ["2024-25"]


def test_question_and_selection_reach_the_agent_once(experiments, calls):
    app = open_app()
    ask(app, QUESTION)

    assert calls == [(QUESTION, "exp-b", "2025-26", [])]
    assert shown(app) == [("user", QUESTION), ("assistant", "answer 1")]


def test_dropdown_change_or_rerender_makes_no_calls(experiments, calls):
    app = open_app()
    app.selectbox[1].select("2024-25").run()
    app.selectbox[0].select("exp-a").run()
    assert calls == []

    ask(app, QUESTION)
    app.selectbox[0].select("exp-b").run()
    app.selectbox[1].select("2024-25").run()
    app.run()
    assert len(calls) == 1
    assert shown(app) == [("user", QUESTION), ("assistant", "answer 1")]


def test_follow_up_uses_new_selection_and_keeps_history(experiments, calls):
    app = open_app()
    ask(app, QUESTION)
    app.selectbox[1].select("2024-25").run()
    ask(app, "And now?")

    assert calls[1] == ("And now?", "exp-b", "2024-25", [QUESTION])
    assert [text for _, text in shown(app)] == [QUESTION, "answer 1", "And now?", "answer 2"]


def test_browser_sessions_are_independent(experiments, calls):
    first, second = open_app(), open_app()
    ask(first, "from first")
    ask(second, "from second")

    assert [history for *_, history in calls] == [[], []]
    second.run()
    assert [text for _, text in shown(second)] == ["from second", "answer 2"]


def test_agent_error_is_shown_and_not_retried(experiments, calls, monkeypatch):
    attempts = []

    def failing(*args):
        attempts.append(args)
        raise LLMError("provider down")

    monkeypatch.setattr("nba_mcp.agent.ask_once", failing)
    app = open_app()
    ask(app, QUESTION)
    app.run()
    assert len(attempts) == 1
    assert shown(app)[-1] == ("assistant", "Error: provider down")


@pytest.mark.parametrize("problem", ["no experiments", "wrong columns"])
def test_unusable_data_disables_questions(tmp_path, monkeypatch, calls, problem):
    monkeypatch.setenv("NBA_EXPERIMENTS_DIR", str(tmp_path))
    if problem == "wrong columns":
        (tmp_path / "old").mkdir()
        (tmp_path / "old" / "evaluation_predictions.csv").write_text("game_id,p_raw\n1,0.5\n")
    app = open_app()
    assert app.chat_input[0].disabled
    assert len(app.warning) + len(app.error) == 1


def test_rerun_waits_for_an_answer_in_progress_and_shows_it(experiments, calls):
    # Stand in for another run of this session that is still waiting for the agent.
    app = open_app()
    conversation = app.session_state["conversation"]
    conversation["lock"].acquire()

    def finish():
        conversation["messages"].append(("assistant", "late answer"))
        conversation["lock"].release()

    threading.Timer(0.5, finish).start()
    app.selectbox[1].select("2024-25").run()
    assert shown(app) == [("assistant", "late answer")]
    assert calls == []
