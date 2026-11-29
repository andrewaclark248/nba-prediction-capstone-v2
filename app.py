"""Streamlit interface. agent.py owns the conversation, the LLM and all MCP calls."""

import threading

import streamlit as st

from nba_mcp.agent import ask_once
from nba_mcp.llm import LLMError
from nba_mcp.predictions import experiments_dir, list_experiments, list_seasons

st.title("NBA model Q&A")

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
