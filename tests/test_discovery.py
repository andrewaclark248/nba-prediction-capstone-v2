"""Start the real server over stdio and check what an MCP client discovers."""

import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def list_tools():
    params = StdioServerParameters(command=sys.executable, args=["-m", "nba_mcp.server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return (await session.list_tools()).tools


def test_get_model_evaluation_is_discoverable():
    tools = asyncio.run(asyncio.wait_for(list_tools(), timeout=20))

    assert [t.name for t in tools] == ["get_model_evaluation"]
    tool = tools[0]
    assert "named NBA season" in tool.description
    properties = tool.inputSchema["properties"]
    assert {name: p["type"] for name, p in properties.items()} == {
        "experiment_id": "string",
        "season": "string",
    }
    assert set(tool.inputSchema["required"]) == {"experiment_id", "season"}
