"""Streamlit pages. Each button below names the function that handles its click."""

import os
import threading
from datetime import datetime

import streamlit as st

from nba_mcp import schedule
from nba_mcp.agent import ToolError, ask_once, ask_predictions, call_prediction_tool
from nba_mcp.display import show_result
from nba_mcp.llm import LLMError
from nba_mcp.predictions import experiments_dir, list_experiments, list_seasons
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
        except LLMError as error:
            retry = " Your question is kept: press Ask to try again." if error.retryable else ""
            page["result"] = ("error", f"{error}{retry}")
        except ToolError as error:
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

    if page["result"]:
        show_result(*page["result"])


# --- Experiment chat: the original page ---------------------------------------------------


def experiment_view():
    # session_state is per browser session, so conversations stay independent.
    # messages: (role, text) pairs shown on screen. history: the agent's record of the conversation.
    conversation = st.session_state.setdefault(
        "conversation", {"messages": [], "history": [], "lock": threading.Lock()}
    )
    # A dropdown change starts a new run even while another run is waiting for the agent.
    # Wait for that answer to be saved, so this run can show it.
    with conversation["lock"]:
        pass

    experiments = list_experiments()
    experiment_id = st.sidebar.selectbox("Experiment", experiments)
    seasons = []
    if experiment_id:
        try:
            seasons = list_seasons(experiment_id)
        except (OSError, ValueError) as error:
            st.sidebar.error(str(error))
    else:
        st.sidebar.warning(f"No experiments found in {experiments_dir()}")
    season = st.sidebar.selectbox("Season", seasons)

    for role, text in conversation["messages"]:
        st.chat_message(role).markdown(text)

    # The question comes in here. chat_input returns text only on the run where it was submitted;
    # any other rerun, such as a dropdown change, gets None and skips this block.
    question = st.chat_input(
        "Ask about your model", disabled=season is None, submit_mode="disable"
    )
    if question:
        conversation["messages"].append(("user", question))
        st.chat_message("user").markdown(question)

        with conversation["lock"], st.chat_message("assistant"), st.spinner("Working..."):
            try:
                # The question goes to the agent here.
                answer, conversation["history"] = ask_once(
                    question, experiment_id, season, conversation["history"]
                )
            except LLMError as error:
                answer = f"Error: {error}"
            # Save before using st again: if a newer run has started, the next st call stops this one.
            conversation["messages"].append(("assistant", answer))

            # The answer appears here.
            st.markdown(answer)


st.title("NBA model Q&A")
EXPERIMENTS, PREDICTIONS = "Experiment chat", "Season predictions"
# Open on the experiment chat only where an experiments folder has been configured.
view = st.sidebar.radio("View", [PREDICTIONS, EXPERIMENTS], index=int("NBA_EXPERIMENTS_DIR" in os.environ))
if view == PREDICTIONS:
    predictions_page()
else:
    experiment_view()
