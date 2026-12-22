"""Turns pandas rows into the API's shapes. Blank values become null."""

import pandas as pd

from api import schemas as s
from player_data import height_text, is_rookie
from team_analysis import COUNT_CATEGORIES, PERCENT_CATEGORIES

COUNTS = list(COUNT_CATEGORIES)
PERCENTS = list(PERCENT_CATEGORIES)
CATEGORIES = [*COUNTS, *PERCENTS]


def blank_to_none(value):
    if value is None or pd.isna(value) or value == "":
        return None
    return value.item() if hasattr(value, "item") else value


def _number(row: dict, column: str) -> float | None:
    return blank_to_none(row.get(column))


def _percents(row: dict) -> dict:
    return {key: row[f"PROJ_{key}_PCT"] for key in PERCENTS}


def per_game(row: dict) -> dict:
    return {**{stat: row[f"PROJ_{stat}"] for stat in COUNTS}, **_percents(row)}


def scores(row: dict) -> dict:
    return {key: row[f"Z_{key}"] for key in CATEGORIES}


def _injury(row: dict) -> s.Injury | None:
    status = blank_to_none(row.get("INJURY_STATUS"))
    if status is None:
        return None
    return s.Injury(
        status=status,
        return_date=blank_to_none(row.get("RETURN_DATE")),
        games_out=_number(row, "GAMES_OUT_AHEAD"),
    )


def players(frame: pd.DataFrame) -> list[s.Player]:
    return [
        s.Player(
            id=row["PLAYER_ID"],
            rank=row["RANK"],
            name=row["PLAYER_NAME"],
            team=row["TEAM_ABBREVIATION"],
            note=row["NOTE"],
            injury=_injury(row),
            is_rookie=rookie,
            draft_pick=_number(row, "DRAFT_PICK"),
            value=row["VALUE"],
            gp=row["PROJECTED_GP"],
            mpg=row["PROJECTED_MPG"],
            per_game=per_game(row),
            totals={**{stat: row[f"TOTAL_{stat}"] for stat in COUNTS}, **_percents(row)},
            scores=scores(row),
        )
        for row, rookie in zip(frame.to_dict("records"), is_rookie(frame).tolist())
    ]


def rookie_details(frame: pd.DataFrame) -> list[s.RookieDetail]:
    return [
        s.RookieDetail(
            id=row["PLAYER_ID"],
            age=_number(row, "AGE"),
            position=_number(row, "POSITION"),
            height=height_text(row.get("HEIGHT_IN")) or None,
            college=_number(row, "TEAM"),
            college_year=_number(row, "COLLEGE_YEAR"),
            college_class=_number(row, "CLASS"),
            college_gp=_number(row, "GP"),
            college_pts=_number(row, "PTS"),
            college_reb=_number(row, "TREB"),
            college_ast=_number(row, "AST"),
            college_stl=_number(row, "STL"),
            college_blk=_number(row, "BLK"),
            college_bpm=_number(row, "BPM"),
        )
        for row in frame.to_dict("records")
    ]


def average_line(average: dict) -> s.AverageLine:
    return s.AverageLine(
        value=average["VALUE"],
        gp=average["PROJECTED_GP"],
        mpg=average["PROJECTED_MPG"],
        per_game=per_game(average),
        scores=scores(average),
    )
