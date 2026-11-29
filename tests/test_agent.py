"""Agent wiring: scripted LLM, real MCP server over stdio. Independent of evaluate_season."""

import asyncio
import json

import pytest

from nba_mcp.agent import ask_once, server_params, start_agent
from nba_mcp.llm import LLMError, LLMReply, ToolCall

QUESTION = "How accurate was my model in 2025–26?"
ARGS = {"experiment_id": "exp-1", "season": "2025-26"}


class ScriptedLLM:
    """Returns prepared replies in order and records what the agent sent each time."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.tools = []

    async def respond(self, instructions, history, tools):
        self.requests.append(list(history))
        self.tools = tools
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def answer(text):
    return LLMReply(text, [], [{"role": "assistant", "content": text}])


def request_tool(call_id, args, name="get_model_evaluation"):
    call = ToolCall(call_id, name, args if isinstance(args, str) else json.dumps(args))
    item = {"type": "function_call", "call_id": call_id, "name": name, "arguments": call.arguments}
    return LLMReply("", [call], [item])


def run(llm, *questions, params=None):
    async def go():
        async with start_agent(llm, params) as agent:
            return [await agent.ask(q) for q in questions], agent

    return asyncio.run(asyncio.wait_for(go(), timeout=20))


@pytest.fixture
def experiments(tmp_path, monkeypatch):
    folder = tmp_path / "exp-1"
    folder.mkdir()
    (folder / "evaluation_predictions.csv").write_text(
        "season,game_id,home_win,p_home_network\n2025-26,0022500001,1,0.9\n"
    )
    monkeypatch.setenv("NBA_EXPERIMENTS_DIR", str(tmp_path))
    return tmp_path


def test_tool_result_goes_back_with_matching_call_id(experiments):
    # Real server and handler; only the scoring function is stubbed, inside the server process.
    params = server_params()
    params.args = [
        "-c",
        "import nba_mcp.server as s; from nba_mcp.evaluation import SeasonEvaluation as E; "
        "s.evaluate_season = lambda games, season: E(season, len(games), 77, 0.5); s.main()",
    ]
    llm = ScriptedLLM(request_tool("call_abc", ARGS), answer("done"))
    answers, _ = run(llm, QUESTION, params=params)

    assert answers == ["done"]
    assert [t.name for t in llm.tools] == ["get_model_evaluation"]  # discovered definitions
    first, second = llm.requests
    assert first == [{"role": "user", "content": QUESTION}]
    assert second[1]["type"] == "function_call"
    assert second[2]["type"] == "function_call_output"
    assert second[2]["call_id"] == second[1]["call_id"] == "call_abc"
    assert json.loads(second[2]["output"]) == {
        "experiment_id": "exp-1",
        "source_csv": str(experiments / "exp-1" / "evaluation_predictions.csv"),
        "season": "2025-26",
        "games_evaluated": 1,
        "correct_predictions": 77,
        "accuracy": 0.5,
    }


def test_parallel_calls_each_get_their_own_result(experiments):
    a = request_tool("call_a", ARGS | {"experiment_id": "missing-a"})
    b = request_tool("call_b", ARGS | {"experiment_id": "missing-b"})
    both = LLMReply("", a.tool_calls + b.tool_calls, a.items + b.items)
    llm = ScriptedLLM(both, answer("done"))
    run(llm, QUESTION)

    outputs = {i["call_id"]: i["output"] for i in llm.requests[1] if "output" in i}
    assert "missing-a" in outputs["call_a"] and "missing-b" in outputs["call_b"]


@pytest.mark.parametrize(
    "args, expected",
    [
        ({"season": "2025-26"}, "experiment_id"),  # missing required argument
        (ARGS | {"experiment_id": "no-such"}, "no-such"),
        ("{not json", "ERROR"),
    ],
)
def test_tool_errors_are_returned_to_the_llm(experiments, args, expected):
    llm = ScriptedLLM(request_tool("call_1", args), answer("explained"))
    answers, _ = run(llm, QUESTION)

    assert answers == ["explained"]
    output = llm.requests[1][-1]["output"]
    assert output.startswith("ERROR:") and expected in output


def test_clarifying_question_then_follow_up_keeps_history(experiments):
    llm = ScriptedLLM(
        answer("Which experiment_id?"), request_tool("call_1", ARGS), answer("done")
    )
    answers, _ = run(llm, QUESTION, "exp-1")

    assert answers == ["Which experiment_id?", "done"]
    assert [m["content"] for m in llm.requests[1]] == [QUESTION, "Which experiment_id?", "exp-1"]


def test_failed_turn_leaves_history_usable(experiments):
    llm = ScriptedLLM(request_tool("call_1", ARGS), LLMError("provider down"))

    async def go():
        async with start_agent(llm) as agent:
            with pytest.raises(LLMError, match="provider down"):
                await agent.ask(QUESTION)
            return agent.history

    assert asyncio.run(asyncio.wait_for(go(), timeout=20)) == []


def test_endless_tool_requests_stop(experiments):
    llm = ScriptedLLM(*[request_tool(f"call_{i}", "{bad") for i in range(20)])

    async def go():
        async with start_agent(llm) as agent:
            with pytest.raises(LLMError, match="No answer after"):
                await agent.ask(QUESTION)

    asyncio.run(asyncio.wait_for(go(), timeout=20))


def test_ask_once_sends_selection_beside_original_question(experiments):
    llm = ScriptedLLM(request_tool("call_1", ARGS), answer("one"), answer("two"))
    first, history = ask_once(QUESTION, "exp-1", "2025-26", [], llm)
    second, _ = ask_once("And then?", "exp-1", "2024-25", history, llm)

    assert (first, second) == ("one", "two")
    selection, question = llm.requests[0]
    assert question == {"role": "user", "content": QUESTION}
    assert selection["role"] == "developer"
    assert "exp-1" in selection["content"] and "2025-26" in selection["content"]
    assert llm.requests[2][: len(history)] == history  # follow-up carries the first turn
    assert "2024-25" in llm.requests[2][-2]["content"]


def test_ask_once_raises_plain_llm_error_and_keeps_callers_history(experiments):
    history = [{"role": "user", "content": "earlier"}]
    with pytest.raises(LLMError, match="provider down"):
        ask_once(QUESTION, "exp-1", "2025-26", history, ScriptedLLM(LLMError("provider down")))
    assert history == [{"role": "user", "content": "earlier"}]
