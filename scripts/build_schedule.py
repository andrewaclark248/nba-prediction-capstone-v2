"""Write data/schedule_2026_27.csv from the NBA's schedule PDF, and check it against all_combined.

    uv run --with pdfplumber python scripts/build_schedule.py
"""

import re
from pathlib import Path

import pandas as pd
import pdfplumber

from nba_mcp.jobs.training import source_path
from nba_mcp.teams import TEAMS

DATA = Path(__file__).parents[1] / "data"
PDF = DATA / "2026-27-NBA-Regular-Season-Schedule-By-Date.pdf"
CSV = DATA / "schedule_2026_27.csv"
TIME = r"\d{1,2}:\d{2} [AP]M"
# Neutral-site games say "vs"; the second team is still the home team (as game 189 in the data).
ROW = re.compile(rf"(\d+) \w{{3}}\. (\d+/\d+/\d+) (.+?) (?:at|vs) (.+?) {TIME} ({TIME})\b")
NOT_GAMES = re.compile(r"2026-27 NBA REGULAR|AS OF AUGUST|GAME DAY DATE|SUBJECT TO CHANGE|# - SCHEDULE"
                       r"|Emirates NBA Cup: C|[ABDE] - Games? to be played")


def tricode(name: str) -> str:
    """"Boston" -> "BOS". The PDF gives the city, or "LA Lakers" and "LA Clippers"."""
    name = "Los Angeles Lakers" if name == "LA Lakers" else name
    [code] = [code for code, full in TEAMS.items() if full == name or full.startswith(f"{name} ")]
    return code


def read_pdf() -> tuple[pd.DataFrame, list[str]]:
    """The games, and every line that is neither a game nor a known heading or note."""
    rows, unparsed = [], []
    with pdfplumber.open(PDF) as pdf:
        lines = [line for page in pdf.pages for line in page.extract_text().splitlines()]
    for line in lines:
        match = ROW.match(line)
        if match:
            number, date, away, home, eastern = match.groups()
            tipoff = pd.to_datetime(f"{date} {eastern}", format="%m/%d/%y %I:%M %p")
            rows.append({
                "game_id": f"00226{int(number):05d}", "season": "2026-27",
                "game_date": tipoff.date().isoformat(),
                "tipoff_utc": tipoff.tz_localize("America/New_York").tz_convert("UTC").isoformat(),
                "home_tricode": tricode(home), "away_tricode": tricode(away),
            })
        elif not NOT_GAMES.match(line):
            unparsed.append(line)
    return pd.DataFrame(rows), unparsed


def check(games: pd.DataFrame) -> None:
    """Compare with the finished 2026-27 games."""
    columns = ["game_id", "season", "game_date", "tipoff_utc", "home_tricode", "away_tricode"]
    played = pd.read_parquet(source_path(), columns=columns).drop_duplicates("game_id")
    played = played[played["season"] == "2026-27"]
    played = played.assign(game_date=played["game_date"].dt.date.astype(str))
    both = played.merge(games, on="game_id", how="left", suffixes=("", "_pdf"))
    same = pd.Series(True, index=both.index)
    for column in ("game_date", "home_tricode", "away_tricode"):
        same &= both[column] == both[f"{column}_pdf"]
    tipoff = pd.to_datetime(both["tipoff_utc_pdf"], utc=True) == both["tipoff_utc"]
    print(f"Finished 2026-27 games matching on ID, date, home and away: {same.sum()} of {len(both)}")
    print(f"  of those, with the same tipoff time: {(same & tipoff).sum()}")
    if not (same & tipoff).all():
        print(both[~(same & tipoff)].to_string())


if __name__ == "__main__":
    games, unparsed = read_pdf()
    print(f"Games: {len(games)} (distinct IDs: {games['game_id'].nunique()})")
    print(f"Rows not parsed: {len(unparsed)}", *unparsed, sep="\n  ")
    check(games)
    games.to_csv(CSV, index=False)
    print(f"Wrote {CSV}")
