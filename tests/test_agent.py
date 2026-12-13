"""Agent wiring: scripted LLM, the real tools over an in-memory MCP connection."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from nba_mcp import agent, server
from nba_mcp.agent import Agent
from nba_mcp.llm import LLMError, LLMReply, ToolCall

QUESTION = "How accurate was the model in 2025–26?"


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


def request_tool(call_id, args, name="get_validation"):
    call = ToolCall(call_id, name, args if isinstance(args, str) else json.dumps(args))
    item = {"type": "function_call", "call_id": call_id, "name": name, "arguments": call.arguments}
    return LLMReply("", [call], [item])


@pytest.fixture(autouse=True)
def in_memory_server(monkeypatch):
    monkeypatch.setattr(agent, "prediction_session",
                        lambda: create_connected_server_and_client_session(server.predictions))


def ask(llm, history=()):
    return agent.ask_predictions(QUESTION, list(history), llm)


def outputs(request):
    return {i["call_id"]: i["output"] for i in request if "output" in i}


def test_tool_result_goes_back_with_matching_call_id():
    llm = ScriptedLLM(request_tool("call_abc", {"season": "2025-26"}), answer("done"))
    text, history = ask(llm)
    assert text == "done"
    first, second = llm.requests
    assert first == [{"role": "user", "content": QUESTION}]
    result = json.loads(outputs(second)["call_abc"])
    assert result["season"] == "2025-26" and result["summary"]["correct"] == 856
    assert history == [*second, {"role": "assistant", "content": "done"}]


def test_parallel_calls_each_get_their_own_result():
    a, b = (request_tool(f"call_{s}", {"season": s}) for s in ("2025-26", "2026-27"))
    llm = ScriptedLLM(LLMReply("", a.tool_calls + b.tool_calls, a.items + b.items), answer("done"))
    ask(llm)
    for season in ("2025-26", "2026-27"):
        assert json.loads(outputs(llm.requests[1])[f"call_{season}"])["season"] == season


def test_the_llm_is_offered_only_the_allowed_tools():
    llm = ScriptedLLM(answer("hello"))
    ask(llm)
    assert {t.name for t in llm.tools} == {"get_validation", "predict_matchup"}


@pytest.mark.parametrize("name", ["get_2025_26_results", "get_2026_27_results", "anything_else"])
def test_other_tools_are_rejected_without_being_called(name):
    called = []

    async def call_tool(*arguments):
        called.append(arguments)

    session = SimpleNamespace(call_tool=call_tool)
    output = asyncio.run(Agent(session, [], None)._call_tool(ToolCall("c", name, "{}")))
    assert output == "ERROR: tool not allowed" and called == []


@pytest.mark.parametrize("args, expected", [
    ({}, "season"), ({"season": "2019-20"}, "2025-26"), ("{not json", "ERROR")])
def test_tool_errors_are_returned_to_the_llm(args, expected):
    llm = ScriptedLLM(request_tool("call_1", args), answer("explained"))
    text, _ = ask(llm)
    assert text == "explained"
    output = outputs(llm.requests[1])["call_1"]
    assert output.startswith("ERROR:") and expected in output


def test_follow_up_carries_the_conversation():
    llm = ScriptedLLM(answer("Which season?"), answer("done"))
    _, history = ask(llm)
    ask(llm, history)
    assert [m["content"] for m in llm.requests[1]] == [QUESTION, "Which season?", QUESTION]


def test_failed_turn_leaves_the_callers_history_alone():
    history = [{"role": "user", "content": "earlier"}]
    with pytest.raises(LLMError, match="provider down"):
        agent.ask_predictions(QUESTION, history, ScriptedLLM(
            request_tool("call_1", {"season": "2026-27"}), LLMError("provider down")))
    assert history == [{"role": "user", "content": "earlier"}]


def test_endless_tool_requests_stop():
    llm = ScriptedLLM(*[request_tool(f"call_{i}", "{bad") for i in range(20)])
    with pytest.raises(LLMError, match="No answer after"):
        ask(llm)
