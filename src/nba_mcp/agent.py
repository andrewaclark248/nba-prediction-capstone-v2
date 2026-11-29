"""The agent harness: MCP client connection, tool loop and conversation history."""

import asyncio
import json
import os
import signal
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any, Protocol

import httpx
from mcp import ClientSession, McpError, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import Tool

from nba_mcp.llm import (
    LLMError,
    LLMReply,
    OpenAILLM,
    ToolCall,
    context_message,
    tool_result,
    user_message,
)

MAX_LLM_CALLS = 8  # per question, so a confused model cannot loop forever
TOOL_TIMEOUT = timedelta(seconds=60)

INSTRUCTIONS = """\
You answer questions about the user's NBA prediction model.
- Take every performance figure from a tool result. Never estimate or recall one.
- Take tool arguments from the conversation. If a required one, such as experiment_id,
  is missing and cannot be resolved from it, ask the user. Never invent a value.
- A "Selected in the app" note gives the experiment_id and season for the question after
  it. Use them unless that question names others. The latest note replaces earlier ones.
- Write seasons as YYYY-YY with a plain hyphen, e.g. 2025-26.
- Report accuracy as a percentage with the correct and total game counts, and name the
  experiment and source file. If no games were evaluated, say so; that is not 0%.
- If a tool returns an error, explain it and give no figures.
- Keep held-out results and backtests separate, and say which one you give.
- Call predict_matchup only when the user gives the date and the home team. Otherwise ask for them.
- With a forecast, say which date its team form goes through and that it ignores injuries.
- If results are unavailable, say so with the reason.
"""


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

    async def ask(
        self, question: str, experiment_id: str | None = None, season: str | None = None
    ) -> str:
        """Run one user turn: call the LLM, run the tools it requests, repeat until it answers.

        The selection is optional (the CLI has none) and is sent beside the unedited question.
        """
        history = list(self.history)
        if experiment_id and season:
            selection = {"experiment_id": experiment_id, "season": season}
            history.append(context_message(f"Selected in the app: {json.dumps(selection)}"))
        history.append(user_message(question))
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


def server_params() -> StdioServerParameters:
    # The child gets a minimal environment: this setting, but not OPENAI_API_KEY.
    env = {k: os.environ[k] for k in ("NBA_EXPERIMENTS_DIR",) if k in os.environ}
    return StdioServerParameters(command=sys.executable, args=["-m", "nba_mcp.server"], env=env)


@asynccontextmanager
async def start_agent(llm: LLM, params: StdioServerParameters | None = None) -> AsyncIterator[Agent]:
    """Launch the MCP server, discover its tools and yield a ready Agent."""
    async with stdio_client(params or server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            yield Agent(session, tools, llm)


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
    """Answer a typed question with the prediction tools: (answer, updated history)."""
    llm = llm or OpenAILLM()

    async def work(session: ClientSession) -> tuple[str, list[Any]]:
        agent = Agent(session, (await session.list_tools()).tools, llm)
        agent.history = history
        return await agent.ask(question), agent.history

    return _run(work)


def ask_once(
    question: str,
    experiment_id: str,
    season: str,
    history: list[Any],
    llm: LLM | None = None,
) -> tuple[str, list[Any]]:
    """Synchronous entry point for the UI: one turn, returning (answer, updated history).

    The caller keeps the history. Each turn gets its own MCP connection, because a
    connection belongs to one event loop and Streamlit reruns on different threads.
    """

    async def turn() -> tuple[str, list[Any]] | LLMError:
        async with start_agent(llm or OpenAILLM()) as agent:
            agent.history = history
            try:
                return await agent.ask(question, experiment_id, season), agent.history
            except LLMError as error:
                return error  # raised here, it would reach the caller as an ExceptionGroup

    result = asyncio.run(turn())
    if isinstance(result, LLMError):
        raise result
    return result


async def chat(llm: LLM) -> None:
    async with start_agent(llm) as agent:
        # asyncio's own Ctrl-C handler does not interrupt input().
        signal.signal(signal.SIGINT, signal.default_int_handler)
        print("Ask about your NBA model. Type 'exit' to quit.")
        while True:
            try:
                question = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if question.lower() in ("exit", "quit"):
                return
            if not question:
                continue
            try:
                print(f"\nAgent: {await agent.ask(question)}")
            except LLMError as error:
                print(f"\nError: {error}")


def main() -> None:
    try:
        llm = OpenAILLM()
    except LLMError as error:
        sys.exit(str(error))
    try:
        asyncio.run(chat(llm))
    except KeyboardInterrupt:
        pass
