"""MCP entry point. Over stdio, stdout carries the protocol: never print() here."""

from dataclasses import asdict
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field

from nba_mcp.evaluation import evaluate_season
from nba_mcp.predictions import load_predictions, predictions_path

mcp = FastMCP("nba-prediction", log_level="WARNING")  # keep the chat terminal readable


@mcp.tool()
def get_model_evaluation(
    experiment_id: Annotated[
        str, Field(description="Experiment folder name. Ask the user if it is not known.")
    ],
    season: Annotated[
        str,
        Field(
            description='NBA season as YYYY-YY with a plain hyphen, e.g. "2025-26".',
            pattern=r"^\d{4}-\d{2}$",
        ),
    ],
) -> dict[str, Any]:
    """Report how accurately one experiment's model predicted winners in the named NBA season.

    Use this for questions such as "How accurate was my model during the 2025-26 NBA
    season?". Figures are calculated from that experiment's saved game predictions and
    cover only the named season. Returns games_evaluated, correct_predictions, accuracy
    (a fraction; null when no games were evaluated) and source_csv, the file scored.
    """
    path = predictions_path(experiment_id)
    games = load_predictions(path)
    result = evaluate_season(games, season)
    return {"experiment_id": experiment_id, "source_csv": str(path), **asdict(result)}


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
