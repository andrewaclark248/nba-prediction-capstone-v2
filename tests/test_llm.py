"""llm.py with the real OpenAI SDK talking to a local stub instead of OpenAI."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from mcp.types import Tool

from nba_mcp.llm import LLMError, OpenAILLM, ToolCall, tool_result, user_message

TOOL = Tool(name="get_x", description="Gets x.", inputSchema={"type": "object", "properties": {}})
FUNCTION_CALL = {
    "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "get_x",
    "arguments": '{"a": 1}', "status": "completed",
}
MESSAGE = {
    "type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
    "content": [{"type": "output_text", "text": "It is 1.", "annotations": []}],
}


@pytest.fixture
def stub(monkeypatch):
    """Serve queued `outputs` as Responses API replies and record request bodies."""
    outputs, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({
                "id": "resp_1", "object": "response", "created_at": 0, "model": "test-model",
                "status": "completed", "output": outputs.pop(0), "tools": [],
                "tool_choice": "auto", "parallel_tool_calls": True,
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    yield outputs, requests
    server.shutdown()
    server.server_close()


def test_tool_request_round_trip(stub):
    outputs, requests = stub
    outputs += [[FUNCTION_CALL], [MESSAGE]]

    async def go():
        llm = OpenAILLM()
        history = [user_message("What is x?")]
        first = await llm.respond("Be brief.", history, [TOOL])
        history += [*first.items, tool_result(first.tool_calls[0].call_id, "1")]
        return first, await llm.respond("Be brief.", history, [TOOL])

    first, second = asyncio.run(go())
    assert first.tool_calls == [ToolCall("call_1", "get_x", '{"a": 1}')]
    assert (second.text, second.tool_calls) == ("It is 1.", [])

    assert requests[0]["model"] == "test-model"
    assert requests[0]["instructions"] == "Be brief."
    assert requests[0]["tools"][0]["name"] == "get_x"
    assert requests[0]["tools"][0]["parameters"] == TOOL.inputSchema
    user, call, result = requests[1]["input"]  # what OpenAI would actually receive
    assert user == {"role": "user", "content": "What is x?"}
    assert call["type"] == "function_call" and call["call_id"] == "call_1"
    assert result == {"type": "function_call_output", "call_id": "call_1", "output": "1"}


def test_empty_reply_is_an_error(stub):
    stub[0].append([])
    with pytest.raises(LLMError, match="no answer"):
        asyncio.run(OpenAILLM().respond("", [user_message("hi")], []))


def test_missing_settings_are_named(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    with pytest.raises(LLMError, match="OPENAI_API_KEY, OPENAI_MODEL"):
        OpenAILLM()
