"""Read-only endpoints: categories and limits, players and rookies."""

from fastapi import APIRouter, HTTPException, Request

from api import convert
from api import schemas as s
from api.store import DataStore
from league_store import MAX_NAME_LENGTH
from player_data import TINT_LIGHT_FROM, TINT_STRONG_FROM, as_of_text, is_rookie
from team_analysis import (
    COUNT_CATEGORIES,
    DEFAULT_LEAGUE_SIZE,
    MAX_LEAGUE_SIZE,
    MIN_LEAGUE_SIZE,
    PERCENT_CATEGORIES,
    ROSTER_SIZE,
    TRADE_CATEGORY_MOVE,
)

router = APIRouter(tags=["players"])

TITLES = {
    "PTS": "Points",
    "FG3M": "Three-pointers made",
    "REB": "Rebounds",
    "AST": "Assists",
    "STL": "Steals",
    "BLK": "Blocks",
    "TOV": "Turnovers (fewer is better)",
    "FG": "Field-goal percentage",
    "FT": "Free-throw percentage",
}


SHORT_LABELS = {"FG3M": "3PM", "FG": "FG%", "FT": "FT%"}  # the rest are their keys


def _data(request: Request) -> DataStore:
    return request.app.state.data


@router.get("/meta")
def meta(request: Request) -> s.Meta:
    labels = {**COUNT_CATEGORIES, **{key: v[0] for key, v in PERCENT_CATEGORIES.items()}}
    return s.Meta(
        categories=[
            s.CategoryInfo(
                key=key,
                label=label,
                short_label=SHORT_LABELS.get(key, key),
                title=TITLES[key],
                is_percent=key in PERCENT_CATEGORIES,
            )
            for key, label in labels.items()
        ],
        roster_size=ROSTER_SIZE,
        default_league_size=DEFAULT_LEAGUE_SIZE,
        min_league_size=MIN_LEAGUE_SIZE,
        max_league_size=MAX_LEAGUE_SIZE,
        max_team_name_length=MAX_NAME_LENGTH,
        tint_light_from=TINT_LIGHT_FROM,
        tint_strong_from=TINT_STRONG_FROM,
        trade_category_move=TRADE_CATEGORY_MOVE,
        views=_data(request).views(),
    )


@router.get("/players")
def players(request: Request, view: s.View = "current") -> s.PlayerList:
    """Every projected player, best first."""
    projections = _data(request).projections(view)
    return s.PlayerList(
        view=view,
        as_of=as_of_text(projections.players, view.capitalize()),
        updated_at=projections.updated_at.isoformat(timespec="seconds"),
        players=convert.players(projections.players),
    )


@router.get("/players/{player_id}")
def player(request: Request, player_id: int) -> s.PlayerDetail:
    data = _data(request)
    frame = data.players()
    row = frame[frame["PLAYER_ID"] == player_id]
    if row.empty:
        raise HTTPException(404, "That player isn't in the current projections.")
    values = row.iloc[0].to_dict()

    preseason = None
    if "preseason" in data.views():
        before = data.players("preseason")
        before = before[before["PLAYER_ID"] == player_id]
        if not before.empty:
            line = before.iloc[0]
            preseason = s.PreseasonLine(
                rank=line["RANK"], value=line["VALUE"],
                gp=line["PROJECTED_GP"], mpg=line["PROJECTED_MPG"],
            )
    rookie = None
    if is_rookie(row).iloc[0]:
        details = data.rookie_details()
        found = convert.rookie_details(details[details["PLAYER_ID"] == player_id])
        rookie = found[0] if found else None

    def number(column: str) -> float | None:
        return convert.blank_to_none(values.get(column))

    return s.PlayerDetail(
        player=convert.players(row)[0],
        played_gp=number("ACTUAL_GP"),
        played_minutes=number("ACTUAL_MIN"),
        remaining_gp=number("ROS_GP"),
        remaining_mpg=number("ROS_MPG"),
        minutes_this_season_weight=number("MINUTES_OBS_WEIGHT"),
        preseason=preseason,
        rookie=rookie,
    )


@router.get("/rookies/details")
def rookies(request: Request) -> list[s.RookieDetail]:
    """Draft-age, size and college details for the rookies in either view."""
    data = _data(request)
    ids: set[int] = set()
    for view in data.views():
        frame = data.players(view)
        ids |= set(frame.loc[is_rookie(frame), "PLAYER_ID"])
    details = data.rookie_details()
    return convert.rookie_details(details[details["PLAYER_ID"].isin(ids)])


@router.get("/out-for-season")
def out_for_season(request: Request) -> list[s.OutPlayer]:
    """Players left out of the current projections because their season is over."""
    return [
        s.OutPlayer(id=row.PLAYER_ID, name=row.PLAYER_NAME, team=row.TEAM_ABBREVIATION)
        for row in _data(request).out_for_season().itertuples()
    ]
