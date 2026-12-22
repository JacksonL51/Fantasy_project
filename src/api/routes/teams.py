"""The user's saved teams. Every change saves right away."""

from fastapi import APIRouter, HTTPException, Request

from api import schemas as s
from api.store import TeamStore
from league_store import League, Team, add_team, default_team_name, delete_team, name_problem
from team_analysis import DEFAULT_LEAGUE_SIZE

router = APIRouter(prefix="/teams", tags=["teams"])


def _teams(request: Request) -> TeamStore:
    return request.app.state.teams


def _league(league: League) -> s.LeagueOut:
    return s.LeagueOut(
        teams=[
            s.TeamOut(id=t.id, name=t.name, league_size=t.league_size, roster=t.roster)
            for t in league.teams
        ],
        active_id=league.active_id,
        next_name=default_team_name(league.teams),
        problem=league.problem,
    )


def _find(league: League, team_id: int) -> Team:
    team = league.team(team_id)
    if team is None:
        raise HTTPException(404, "That team no longer exists.")
    return team


def _check_name(name: str, league: League, ignoring_id: int | None = None) -> None:
    problem = name_problem(name, league.teams, ignoring_id=ignoring_id)
    if problem:
        raise HTTPException(409, problem)


def _check_roster(roster: list[int]) -> None:
    if len(set(roster)) != len(roster):
        raise HTTPException(422, "A player can only be on the roster once.")


@router.get("")
def read(request: Request) -> s.LeagueOut:
    return _league(_teams(request).read())


@router.post("", status_code=201)
def create(request: Request, new: s.NewTeam) -> s.LeagueOut:
    """Save a new team and make it the active one."""
    _check_roster(new.roster)
    with _teams(request).change() as league:
        name = default_team_name(league.teams) if new.name is None else new.name
        _check_name(name, league)
        add_team(league, Team(name, new.league_size or DEFAULT_LEAGUE_SIZE, list(new.roster)))
    return _league(league)


# Declared before /{team_id}, so "active" isn't read as a team ID.
@router.put("/active")
def activate(request: Request, active: s.ActiveTeam) -> s.LeagueOut:
    with _teams(request).change() as league:
        league.active_id = _find(league, active.id).id
    return _league(league)


@router.patch("/{team_id}")
def update(request: Request, team_id: int, changes: s.TeamChanges) -> s.LeagueOut:
    """Change only the fields sent."""
    if changes.roster is not None:
        _check_roster(changes.roster)
    with _teams(request).change() as league:
        team = _find(league, team_id)
        if changes.name is not None:
            _check_name(changes.name, league, ignoring_id=team_id)
            team.name = changes.name.strip()
        if changes.league_size is not None:
            team.league_size = changes.league_size
        if changes.roster is not None:
            team.roster = list(changes.roster)
    return _league(league)


@router.delete("/{team_id}")
def delete(request: Request, team_id: int) -> s.LeagueOut:
    with _teams(request).change() as league:
        _find(league, team_id)
        delete_team(league, team_id)
    return _league(league)
