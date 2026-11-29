"""Streamlit pages. Each button below names the function that handles its click."""

import threading
from datetime import datetime

import streamlit as st

from nba_mcp import schedule
from nba_mcp.agent import SAMPLE_QUESTIONS, ToolError, ask_predictions, call_prediction_tool
from nba_mcp.display import show_result
from nba_mcp.llm import LLMError
from nba_mcp.teams import TEAMS

# --- Season predictions: button handlers --------------------------------------------------
# A handler runs once per click. It saves (kind, value) as the page's result, and the page draws
# it on every run. The lock makes a page run that starts during a request wait for its result.


def handle_2025_26_report():
    page = st.session_state["predictions"]
    with page["lock"]:
        page["result"] = None
        try:
            page["result"] = ("report_2025", call_prediction_tool("get_2025_26_results"))
        except ToolError as error:
            page["result"] = ("error", str(error))


def handle_2026_27_report():
    page = st.session_state["predictions"]
    with page["lock"]:
        page["result"] = None
        try:
            page["result"] = ("report_2026", call_prediction_tool("get_2026_27_results"))
        except ToolError as error:
            page["result"] = ("error", str(error))


def handle_matchup():
    page = st.session_state["predictions"]
    games = load_schedule()
    game = games[games["game_id"] == st.session_state["game"]]
    if game.empty:
        page["result"] = ("error", "That game has tipped off. Choose another.")
        return
    game = game.iloc[0]
    arguments = {"home_team": game["home_team"], "away_team": game["away_team"],
                 "game_date": game["game_date"]}
    with page["lock"]:
        page["result"] = None
        try:
            page["result"] = ("matchup", call_prediction_tool("predict_matchup", arguments))
        except ToolError as error:
            page["result"] = ("error", str(error))


def handle_question():
    """The only handler that uses the LLM: the agent decides which tools to call."""
    page, question = st.session_state["predictions"], st.session_state["question"]
    with page["lock"]:
        page["result"] = None
        if not question.strip():
            page["result"] = ("error", "Type a question first.")
            return
        try:
            answer, page["history"] = ask_predictions(question, page["history"])
            page["result"] = ("answer", answer)
        except (LLMError, ToolError) as error:
            page["result"] = ("error", str(error))


# --- Season predictions: matchup dropdowns ------------------------------------------------


@st.cache_data(ttl=60)  # a game leaves the list within a minute of tipoff
def load_schedule():
    return schedule.remaining_games()


def choose(column, label, key, options, format_func):
    """A dropdown that goes back to its first option when its choice is no longer offered."""
    if st.session_state.get(key) not in options:
        st.session_state.pop(key, None)
    return column.selectbox(label, options, format_func=format_func, key=key)


def matchup_controls():
    try:
        games = load_schedule()
    except FileNotFoundError as error:
        st.error(str(error))
        st.button("Predict matchup", disabled=True)
        return
    left, right = st.columns(2)
    playing = sorted({*games["home_team"], *games["away_team"]})
    team_1 = choose(left, "Team 1", "team_1", playing, TEAMS.get)
    team_2 = choose(right, "Team 2", "team_2", schedule.opponents(team_1, games), TEAMS.get)
    between = schedule.games_between(team_1, team_2, games).set_index("game_id")

    def label(game_id):
        game = between.loc[game_id]
        day = datetime.fromisoformat(game["game_date"])
        return f"{day:%b} {day.day} · {game['away_team']} @ {game['home_team']}"

    game_id = choose(st, "Game", "game", list(between.index), label)
    st.button("Predict matchup", on_click=handle_matchup, disabled=game_id is None)


# --- Season predictions: page -------------------------------------------------------------


def predictions_page():
    page = st.session_state.setdefault(
        "predictions", {"result": None, "history": [], "lock": threading.Lock()})
    with page["lock"]:
        pass

    left, right = st.columns(2)
    left.button("2025–26 season report", on_click=handle_2025_26_report, width="stretch")
    right.button("2026–27 season report", on_click=handle_2026_27_report, width="stretch")

    matchup_controls()

    st.text_area("Question", key="question",
                 placeholder="How did the model do on Detroit games last season?")
    st.button("Ask", on_click=handle_question)
    st.caption("Ask about the model's game predictions and accuracy for 2025-26 and 2026-27.")
    with st.expander("Sample questions"):
        for question in SAMPLE_QUESTIONS:
            st.code(question, language=None)  # has a copy button

    if page["result"]:
        show_result(*page["result"])


st.title("NBA model Q&A")
predictions_page()
