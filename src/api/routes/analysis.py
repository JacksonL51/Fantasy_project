"""Team feedback and trades. They take a roster, not a team ID, so unsaved teams work too."""

from fastapi import APIRouter, HTTPException, Request

from api import convert
from api import schemas as s
from team_analysis import analyze_trade, average_player, evaluate_team, team_feedback

router = APIRouter(prefix="/analysis", tags=["analysis"])


def _split(roster: list[int], known: set[int]) -> tuple[list[int], list[int]]:
    """Roster players with a projection, and those without (such as out for the season)."""
    return [p for p in roster if p in known], [p for p in roster if p not in known]


def _no_repeats(ids: list[int]) -> None:
    if len(set(ids)) != len(ids):
        raise HTTPException(422, "A player is listed twice.")


@router.post("/team")
def team(request: Request, body: s.TeamRequest) -> s.TeamAnalysis:
    _no_repeats(body.roster)
    players = request.app.state.data.players()
    roster, missing = _split(body.roster, set(players["PLAYER_ID"]))
    if not roster:
        return s.TeamAnalysis(
            size=0, average_gp=None, categories=[], feedback=[], not_projected=missing
        )
    report = evaluate_team(players, roster)
    rows = players[players["PLAYER_ID"].isin(roster)]
    return s.TeamAnalysis(
        size=report.size,
        average_gp=report.average_gp,
        categories=[
            s.TeamCategory(
                key=key, label=row["LABEL"], total=row["TOTAL"],
                per_game=row["PER_GAME"], score=row["SCORE"],
            )
            for key, row in report.categories.iterrows()
        ],
        feedback=team_feedback(report, rows),
        not_projected=missing,
    )


@router.post("/trade")
def trade(request: Request, body: s.TradeRequest) -> s.TradeAnalysis:
    _no_repeats(body.roster)
    _no_repeats([*body.giving, *body.getting])
    players = request.app.state.data.players()
    known = set(players["PLAYER_ID"])
    roster, missing = _split(body.roster, known)
    if not body.giving and not body.getting:
        raise HTTPException(422, "Choose at least one player for the trade.")
    if not set(body.giving) <= set(roster):
        raise HTTPException(422, "You can only give players who are on this roster.")
    if set(body.getting) & set(body.roster):
        raise HTTPException(422, "You can't get a player who is already on this roster.")
    if not set(body.getting) <= known:
        raise HTTPException(422, "A player you'd get isn't in the current projections.")
    if not roster:
        raise HTTPException(422, "Add players to this team first.")

    report = analyze_trade(players, roster, body.giving, body.getting, body.league_size)

    def average(rows) -> s.AverageLine | None:
        return convert.average_line(average_player(rows)) if len(rows) > 1 else None

    return s.TradeAnalysis(
        verdict=report.verdict,
        overall_change=report.overall_change,
        value_out=report.value_out,
        value_in=report.value_in,
        categories=[
            s.TradeCategory(
                key=key, label=row["LABEL"], before=row["TOTAL"],
                after=report.after.loc[key, "TOTAL"], move=report.moves[key],
            )
            for key, row in report.before.iterrows()
        ],
        improved=report.improved,
        declined=report.declined,
        dropped=report.dropped["PLAYER_ID"].tolist(),
        replacements=report.replacements,
        giving_average=average(report.giving),
        getting_average=average(report.getting),
        not_projected=missing,
    )
