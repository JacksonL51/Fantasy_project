"""The shapes the API sends and accepts. The frontend's types are generated from these."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from team_analysis import MAX_LEAGUE_SIZE, MIN_LEAGUE_SIZE, ROSTER_SIZE

View = Literal["current", "preseason"]
Category = Literal["PTS", "FG3M", "REB", "AST", "STL", "BLK", "TOV", "FG", "FT"]
CategoryValues = dict[Category, float]
PlayerIds = Annotated[list[int], Field(max_length=ROSTER_SIZE)]
LeagueSize = Annotated[int, Field(ge=MIN_LEAGUE_SIZE, le=MAX_LEAGUE_SIZE)]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CategoryInfo(BaseModel):
    key: Category
    label: str
    short_label: str  # for table headers, such as "3PM"
    title: str
    is_percent: bool


class Meta(BaseModel):
    categories: list[CategoryInfo]
    roster_size: int
    default_league_size: int
    min_league_size: int
    max_league_size: int
    max_team_name_length: int
    tint_light_from: float
    tint_strong_from: float
    trade_category_move: float  # a category change this big counts as better or worse
    views: list[View]  # the projection files that exist


class Injury(BaseModel):
    status: str
    return_date: str | None
    games_out: float | None


class Player(BaseModel):
    id: int
    rank: int
    name: str
    team: str
    note: str
    injury: Injury | None
    is_rookie: bool
    draft_pick: int | None
    value: float
    gp: float
    mpg: float
    per_game: CategoryValues  # FG and FT are percentages from 0 to 100, here and in totals
    totals: CategoryValues
    scores: CategoryValues  # category z-scores; above 0 is better, including turnovers


class PlayerList(BaseModel):
    view: View
    as_of: str  # ready to show, such as "As of Dec 20, 2026"
    updated_at: str
    players: list[Player]


class RookieDetail(BaseModel):
    id: int
    age: float | None
    position: str | None
    height: str | None
    college: str | None
    college_year: int | None  # the year the final season ended
    college_class: str | None
    college_gp: float | None
    college_pts: float | None
    college_reb: float | None
    college_ast: float | None
    college_stl: float | None
    college_blk: float | None
    college_bpm: float | None


class PreseasonLine(BaseModel):
    rank: int
    value: float
    gp: float
    mpg: float


class PlayerDetail(BaseModel):
    player: Player
    played_gp: float | None
    played_minutes: float | None
    remaining_gp: float | None
    remaining_mpg: float | None
    minutes_this_season_weight: float | None  # 0 to 1: how much this season's minutes count
    preseason: PreseasonLine | None
    rookie: RookieDetail | None


class OutPlayer(BaseModel):
    id: int
    name: str
    team: str


class TeamOut(BaseModel):
    id: int
    name: str
    league_size: int
    roster: list[int]


class LeagueOut(BaseModel):
    teams: list[TeamOut]
    active_id: int | None
    next_name: str  # the first free default name
    problem: str | None  # set when a saved file could not be read


class NewTeam(Request):
    name: str | None = None  # blank uses the next free default name
    league_size: LeagueSize | None = None
    roster: PlayerIds = []


class TeamChanges(Request):
    name: str | None = None
    league_size: LeagueSize | None = None
    roster: PlayerIds | None = None


class ActiveTeam(Request):
    id: int


class TeamRequest(Request):
    roster: PlayerIds


class TeamCategory(BaseModel):
    key: Category
    label: str
    total: float
    per_game: float
    score: float


class TeamAnalysis(BaseModel):
    size: int
    average_gp: float | None
    categories: list[TeamCategory]
    feedback: list[str]
    not_projected: list[int]  # roster players with no projection, left out of the numbers


class TradeRequest(Request):
    roster: PlayerIds
    giving: PlayerIds = []
    getting: PlayerIds = []
    league_size: LeagueSize


class TradeCategory(BaseModel):
    key: Category
    label: str
    before: float
    after: float
    move: float  # above 0 helps, including fewer turnovers


class AverageLine(BaseModel):
    value: float
    gp: float
    mpg: float
    per_game: CategoryValues
    scores: CategoryValues


class TradeAnalysis(BaseModel):
    verdict: str
    overall_change: float
    value_out: float
    value_in: float
    categories: list[TradeCategory]
    improved: list[str]
    declined: list[str]
    dropped: list[int]
    replacements: int
    giving_average: AverageLine | None  # a side with 2+ players as one player
    getting_average: AverageLine | None
    not_projected: list[int]
