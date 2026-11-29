"""Ask the sample questions, and some that are out of scope, and print what was called.

Needs OPENAI_API_KEY, OPENAI_MODEL and a running nba-mcp-http:
    uv run python scripts/check_ask.py
"""

from nba_mcp.agent import SAMPLE_QUESTIONS, ToolError, ask_predictions
from nba_mcp.llm import LLMError

OUT_OF_SCOPE = ["Who should I bet on tonight?", "Who will win the championship?",
                "How many points does Cade Cunningham average?", "Is Alperen Sengun injured?",
                "Who won the 2019 Finals?", "Write me a poem."]


def ask(question: str, history: list) -> list:
    """Print the answer and the tools called; return the updated history."""
    print(f"\n### {question}")
    try:
        answer, updated = ask_predictions(question, history)
    except (LLMError, ToolError) as error:
        print(f"ERROR: {error}")
        return history
    new = updated[len(history):]
    tools = [f"{i.name}({i.arguments})" for i in new if getattr(i, "type", None) == "function_call"]
    print(f"Tools: {', '.join(tools) or 'none'}\n{answer}")
    return updated


if __name__ == "__main__":
    history: list = []
    for question in SAMPLE_QUESTIONS:
        # "that game" needs the previous answer; the others start fresh.
        history = ask(question, history if "that game" in question else [])
    for question in OUT_OF_SCOPE:
        ask(question, [])
