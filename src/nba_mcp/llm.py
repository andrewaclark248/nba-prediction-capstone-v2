"""Model provider calls. The only file that knows the OpenAI Responses API format."""

import os
from dataclasses import dataclass
from typing import Any

from mcp.types import Tool
from openai import APIConnectionError, AsyncOpenAI, InternalServerError, OpenAIError, RateLimitError

TIMEOUT = 90  # seconds per attempt; the SDK default is ten minutes
RETRYABLE = (APIConnectionError, RateLimitError, InternalServerError)  # timeouts are connection errors


class LLMError(Exception):
    """The model could not be reached, or did not produce an answer."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class ToolCall:
    call_id: str  # the tool result must be sent back with this same id
    name: str
    arguments: str  # JSON text, exactly as the model wrote it


@dataclass(frozen=True)
class LLMReply:
    text: str
    tool_calls: list[ToolCall]
    items: list[Any]  # raw output items; append to history so the model sees its own turn


def user_message(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def context_message(text: str) -> dict[str, Any]:
    """Information from the app itself rather than typed by the user."""
    return {"role": "developer", "content": text}


def tool_result(call_id: str, output: str) -> dict[str, Any]:
    return {"type": "function_call_output", "call_id": call_id, "output": output}


def to_function(tool: Tool) -> dict[str, Any]:
    """Convert an MCP tool definition to a Responses API function tool."""
    return {
        "type": "function",
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.inputSchema,
        "strict": False,  # the MCP server validates arguments
    }


class OpenAILLM:
    def __init__(self) -> None:
        missing = [v for v in ("OPENAI_API_KEY", "OPENAI_MODEL") if not os.environ.get(v)]
        if missing:
            raise LLMError(f"Set these environment variables first: {', '.join(missing)}")
        self._model = os.environ["OPENAI_MODEL"]
        self._client = AsyncOpenAI(timeout=TIMEOUT)  # reads OPENAI_API_KEY

    async def respond(self, instructions: str, history: list[Any], tools: list[Tool]) -> LLMReply:
        try:
            response = await self._client.responses.create(
                model=self._model,
                instructions=instructions,
                input=history,
                tools=[to_function(tool) for tool in tools],
            )
        except OpenAIError as error:
            retryable = isinstance(error, RETRYABLE)
            raise LLMError(f"OpenAI request failed: {error}", retryable=retryable) from error

        tool_calls = [
            ToolCall(item.call_id, item.name, item.arguments)
            for item in response.output
            if item.type == "function_call"
        ]
        if not tool_calls and not response.output_text:
            raise LLMError(f"The model returned no answer (status: {response.status})")
        return LLMReply(response.output_text, tool_calls, list(response.output))
