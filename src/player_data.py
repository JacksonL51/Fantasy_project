"""Loads the projection files for display: ranks, player notes, as-of dates and rookie details.

Shared by the Streamlit pages (through app_shared.py) and the API (src/api). It has no
Streamlit and no caching; each app caches in its own way. Rankings are always computed from
the projections, never read from player_rankings.csv, which can be older.
"""

import unicodedata
from pathlib import Path

import pandas as pd

from rankings import PRESEASON_PROJECTIONS_PATH, PROJECTIONS_PATH, rank_players

CURRENT = "Current"
PRESEASON = "Preseason"

DATA_DIR = PROJECTIONS_PATH.parent.parent
OUT_FOR_SEASON_PATH = PROJECTIONS_PATH.parent / "out_for_season.csv"
ROOKIE_DETAIL_FILES = {
    "college": DATA_DIR / "processed" / "college_stats.csv",
    "ages": DATA_DIR / "raw" / "rookie_ages.csv",
    "positions": DATA_DIR / "raw" / "player_positions.csv",
}

# Category tint: blue is a strength, red is a weakness, no tint is near average. The bands
# are category z-scores from rankings.py, with turnovers already flipped so blue is good.
TINT_LIGHT_FROM = 1.0
TINT_STRONG_FROM = 2.0


def plain_text(text: str) -> str:
    """Lowercase and strip accents, so 'jokic' finds 'Jokić'."""
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def injury_note(row: pd.Series, view: str = CURRENT) -> str:
    """'Out until Dec 21' / 'Day-to-day' from the injury columns; blank when healthy.
    In the preseason view: 'Out first 11 games'."""
    status = row.get("INJURY_STATUS")
    if pd.isna(status) or not status:
        return ""
    if view == PRESEASON:
        games = row.get("GAMES_OUT_AHEAD")
        return f"Out first {int(round(games))} games" if pd.notna(games) else "Injured"
    if status == "GTD":
        return "Day-to-day"
    back = pd.to_datetime(row.get("RETURN_DATE"), errors="coerce")
    return f"Out until {back:%b} {back.day}" if pd.notna(back) else "Out, no timetable"


def data_note(row: pd.Series, view: str = CURRENT) -> str:
    injury = injury_note(row, view)
    base = _history_note(row)
    return " · ".join(note for note in (injury, base) if note)


def _history_note(row: pd.Series) -> str:
    if row["NO_PRIOR_DATA"]:
        if row.get("ROOKIE_PRIOR", False) == True:  # noqa: E712 (numpy bools)
            pick = row.get("DRAFT_PICK")
            return f"Rookie, pick {int(pick)}" if pd.notna(pick) else "Rookie, undrafted"
        return "No recent NBA seasons"
    if row["STALE_DATA"]:
        return "Missed last season"
    return ""


def read_players(path: str | Path, view: str = CURRENT) -> pd.DataFrame:
    """The projections in a file with ranks, value, category scores and notes, best first."""
    projections = pd.read_csv(path)
    rankings = rank_players(projections).drop(columns=["PLAYER_NAME", "TEAM_ABBREVIATION"])
    frame = rankings.merge(projections, on="PLAYER_ID", how="left", validate="one_to_one")
    frame["NOTE"] = frame.apply(data_note, axis=1, view=view)
    frame["SEARCH_NAME"] = frame["PLAYER_NAME"].map(plain_text)
    return frame


def as_of_text(players: pd.DataFrame, view: str = CURRENT) -> str:
    """'As of Nov 10, 2026' from the projections' AS_OF column (latest game included)."""
    stamp = players["AS_OF"].dropna().astype(str) if "AS_OF" in players.columns else pd.Series(dtype=str)
    stamp = stamp[stamp != ""]
    when = pd.to_datetime(stamp.iloc[0], errors="coerce") if len(stamp) else pd.NaT
    if pd.isna(when):
        return ""
    day = f"{when:%b} {when.day}, {when:%Y}"
    return f"Preseason · opening night {day}" if view == PRESEASON else f"As of {day}"


def read_out_for_season(path: Path = OUT_FOR_SEASON_PATH) -> pd.DataFrame:
    """Players project.py dropped as out for the season (empty if none or no file)."""
    if not path.exists():
        return pd.DataFrame(columns=["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION"])
    return pd.read_csv(path)


def is_rookie(frame: pd.DataFrame) -> pd.Series:
    """Rostered players with no NBA season who got the rookie projection."""
    flag = frame["ROOKIE_PRIOR"] if "ROOKIE_PRIOR" in frame else pd.Series(False, index=frame.index)
    return frame["NO_PRIOR_DATA"].eq(True) & flag.eq(True)


def read_rookie_details(paths: dict[str, Path] = ROOKIE_DETAIL_FILES) -> pd.DataFrame:
    """Age, height, position and final college season keyed by PLAYER_ID.

    Missing files leave their columns out.
    """
    details = pd.DataFrame(columns=["PLAYER_ID"])
    if paths["ages"].exists():
        ages = pd.read_csv(paths["ages"], usecols=["PLAYER_ID", "AGE"])
        details = details.merge(ages, on="PLAYER_ID", how="outer")
    if paths["positions"].exists():
        positions = pd.read_csv(paths["positions"], usecols=["PLAYER_ID", "POSITION", "HEIGHT_IN"])
        details = details.merge(positions.drop_duplicates("PLAYER_ID"), on="PLAYER_ID", how="outer")
    if paths["college"].exists():
        college = pd.read_csv(paths["college"]).drop_duplicates("PLAYER_ID")
        college = college[["PLAYER_ID", "TEAM", "COLLEGE_YEAR", "CLASS", "GP", "PTS", "TREB", "AST", "STL", "BLK", "BPM"]]
        details = details.merge(college, on="PLAYER_ID", how="outer")
    return details


def height_text(inches: float) -> str:
    return f"{int(inches) // 12}'{int(inches) % 12}\"" if pd.notna(inches) else ""
