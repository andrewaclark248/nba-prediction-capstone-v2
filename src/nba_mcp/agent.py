"""The agent harness: MCP client connection, tool loop and conversation history."""

import asyncio
import json
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any, Protocol

import httpx
from mcp import ClientSession, McpError
from mcp.client.streamable_http import streamable_http_client
from mcp.types import Tool

from nba_mcp.llm import (
    LLMError,
    LLMReply,
    OpenAILLM,
    ToolCall,
    tool_result,
    user_message,
)

MAX_LLM_CALLS = 8  # per question, so a confused model cannot loop forever
TOOL_TIMEOUT = timedelta(seconds=60)

LLM_TOOLS = {"get_validation", "predict_matchup"}  # the app's buttons call the others directly

INSTRUCTIONS = """\
You answer questions about this project's NBA home-win prediction model: its predictions
for upcoming games and its accuracy on finished games, for the 2025-26 and 2026-27 seasons
only.
- Every number you state must come from a tool result in this conversation. Use the
  summary for totals and percentages. Never estimate or use outside knowledge.
- Past games and accuracy: call get_validation for the season asked about. If none is
  named, use 2026-27. For comparisons, call it for both. Say whether you're using the
  2025-26 held-out season or the 2026-27 backtest.
- Upcoming games: call predict_matchup. It needs home team, away team and date. If they
  aren't given, ask; never guess. Give probabilities, not certainties.
- "Why is X favored": describe the inputs predict_matchup returns and compare the teams.
  Say these are the model's inputs; don't claim which one mattered most.
- Answer greetings or "what can you do" directly, without tools.
- Out of scope: decline in one sentence and suggest an in-scope question. This covers
  betting advice, championship or season-long favorites, player stats, injuries or news,
  trades, other seasons or sports, and anything unrelated to this model.
"""

SAMPLE_QUESTIONS = [
    "How accurate was the model on the 2025-26 season?",
    "How is the 2026-27 model doing so far, and does it beat the home-court baseline?",
    "Which 5 teams does the model predict most accurately in 2026-27?",
    "Which teams does the model struggle with most in 2025-26?",
    "Who wins the Detroit Pistons at Boston Celtics game on 2026-12-20?",
    "Why does the model favor the home team in that game?",
    "How often is the model right when it picks the away team?",
    "What were the model's most confident wrong picks on Pistons games this season?",
]


class LLM(Protocol):
    async def respond(
        self, instructions: str, history: list[Any], tools: list[Tool]
    ) -> LLMReply: ...


class Agent:
    def __init__(self, session: ClientSession, tools: list[Tool], llm: LLM) -> None:
        self.session = session
        self.tools = tools
        self.llm = llm
        self.history: list[Any] = []

    async def ask(self, question: str) -> str:
        """Run one user turn: call the LLM, run the tools it requests, repeat until it answers."""
        history = [*self.history, user_message(question)]
        for _ in range(MAX_LLM_CALLS):
            reply = await self.llm.respond(INSTRUCTIONS, history, self.tools)
            history += reply.items
            if not reply.tool_calls:
                self.history = history  # saved only on success, so a failed turn leaves no trace
                return reply.text
            for call in reply.tool_calls:
                history.append(tool_result(call.call_id, await self._call_tool(call)))
        raise LLMError(f"No answer after {MAX_LLM_CALLS} model calls")

    async def _call_tool(self, call: ToolCall) -> str:
        """Run one tool through MCP. Failures become text so the LLM can react to them."""
        print(f"[tool call]   {call.name}({call.arguments})", file=sys.stderr)
        if call.name not in LLM_TOOLS:
            return "ERROR: tool not allowed"
        try:
            arguments = json.loads(call.arguments)
            result = await self.session.call_tool(call.name, arguments, TOOL_TIMEOUT)
            text = "\n".join(c.text for c in result.content if c.type == "text")
            if result.isError:
                output = f"ERROR: {text}"
            elif result.structuredContent is not None:
                # The same data as the text, without indentation.
                output = json.dumps(result.structuredContent, separators=(",", ":"))
            else:
                output = text
        except (ValueError, McpError) as error:  # bad JSON or arguments, or an MCP failure
            output = f"ERROR: {error}"
        print(f"[tool result] {output[:500]}", file=sys.stderr)
        return output


def mcp_url() -> str:
    return f"http://127.0.0.1:{os.environ.get('NBA_MCP_PORT', '8010')}/mcp"


class ToolError(Exception):
    """A prediction tool could not be reached, or failed."""


@asynccontextmanager
async def prediction_session() -> AsyncIterator[ClientSession]:
    """Connect to the prediction tools' HTTP server, which must already be running."""
    url = mcp_url()
    timeout = httpx.Timeout(10, read=TOOL_TIMEOUT.total_seconds())
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        async with streamable_http_client(url, http_client=client) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


def _run(work: Callable[[ClientSession], Awaitable[Any]]) -> Any:
    """Run one piece of work on a new connection, from synchronous code."""

    async def connected() -> Any:
        async with prediction_session() as session:
            try:
                return await work(session), None
            except (LLMError, ToolError) as error:
                return None, error  # raised here, it would become an ExceptionGroup

    cause: BaseException | None = None
    try:
        result, error = asyncio.run(connected())
    except* (httpx.HTTPError, McpError, OSError) as group:
        cause = group  # an error raised in here would become an ExceptionGroup too
    if cause:
        while isinstance(cause, BaseExceptionGroup):
            cause = cause.exceptions[0]
        raise ToolError(f"The MCP server at {mcp_url()} is not available ({cause}).") from cause
    if error:
        raise error
    return result


def call_prediction_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call one known tool directly, with no LLM, and return its structured value."""

    async def work(session: ClientSession) -> dict[str, Any]:
        result = await session.call_tool(name, arguments or {}, TOOL_TIMEOUT)
        if result.isError or result.structuredContent is None:
            text = "\n".join(c.text for c in result.content if c.type == "text")
            raise ToolError(text or f"{name} returned no data.")
        return result.structuredContent

    return _run(work)


def ask_predictions(question: str, history: list[Any], llm: LLM | None = None) -> tuple[str, list[Any]]:
    """Answer a typed question with its two allowed tools: (answer, updated history)."""
    llm = llm or OpenAILLM()

    async def work(session: ClientSession) -> tuple[str, list[Any]]:
        tools = [t for t in (await session.list_tools()).tools if t.name in LLM_TOOLS]
        agent = Agent(session, tools, llm)
        agent.history = history
        return await agent.ask(question), agent.history

    return _run(work)
