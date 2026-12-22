"""How accurate have the preseason projections been so far this season?

Read-only. Compares per-game projections with actual per-game stats over the games played so
far, and puts the result next to the same point (same average team games played) in past
seasons, so early-season noise has a yardstick.

- Value is per game: each line is scaled to 82 games before rankings.rank_players, so games
  played (injuries) don't enter; availability is reported separately.
- Players scored: 5+ games so far and 10+ actual MPG.
- Baselines: "last season" = each player's previous-season per-game line (players with one).
- This season's preseason = projections_preseason.csv (it applies injuries known heading into
  the season, with hindsight; per-game lines are barely affected). Past seasons = the cached
  preseason projections from analysis/inseason_minutes.py (no injuries).

Writes analysis/results/preseason_accuracy.json and preseason_accuracy_players.csv.
"""

from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
sys.path.insert(0, "analysis")

import inseason_minutes as IM  # noqa: E402
from gamelogs import load_gamelogs  # noqa: E402
from rankings import rank_players  # noqa: E402

STATS = ["PTS", "FG3M", "REB", "AST", "STL", "BLK", "TOV", "FGM", "FGA", "FTM", "FTA"]
SHOWN = ["PTS", "FG3M", "REB", "AST", "STL", "BLK", "TOV"]
MIN_GP, MIN_MPG = 5, 10.0
CURRENT_YEAR = 2027
RESULTS = os.path.join("analysis", "results")


def per_game_value(lines: pd.DataFrame) -> pd.Series:
    """Per-game fantasy value (indexed by PLAYER_ID) from per-game columns STATS + MPG."""
    frame = pd.DataFrame({"PLAYER_ID": lines.index, "PLAYER_NAME": "", "TEAM_ABBREVIATION": ""})
    for s in STATS:
        frame[f"TOTAL_{s}"] = lines[s].to_numpy() * 82
    frame["PROJECTED_GP"] = 82.0
    frame["PROJECTED_SEASON_MIN"] = lines["MPG"].to_numpy() * 82
    ranked = rank_players(frame)
    return ranked.set_index("PLAYER_ID")["VALUE"]


def actual_lines(logs: pd.DataFrame) -> pd.DataFrame:
    g = logs.groupby("PLAYER_ID")
    out = g[STATS].mean()
    out["MPG"] = g["MIN"].mean()
    out["GP"] = g.size()
    out["PLAYER_NAME"] = g["PLAYER_NAME"].last()
    out["TEAM"] = g["TEAM_ABBREVIATION"].last()
    return out


def projected_lines(prior: pd.DataFrame) -> pd.DataFrame:
    p = prior.set_index("PLAYER_ID")
    out = pd.DataFrame({s: p[f"PROJ_{s}"] for s in STATS})
    out["MPG"] = p["PROJECTED_MPG"]
    out["PROJ_GP"] = p["PROJECTED_GP"]
    return out


def last_season_lines(history: pd.DataFrame, year: int) -> pd.DataFrame:
    last = history[history["SEASON_YEAR"] == year - 1].drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID")
    last = last[last["GP"] >= 10]
    out = pd.DataFrame({s: last[s] / last["GP"] for s in STATS})
    out["MPG"] = last["MIN"] / last["GP"]
    return out


def score(actual: pd.DataFrame, pred: pd.DataFrame, label: str) -> dict:
    ids = actual.index.intersection(pred.index)
    a, p = actual.loc[ids], pred.loc[ids]
    va, vp = per_game_value(a), per_game_value(p)
    out = {"source": label, "players": int(len(ids)),
           "value_spearman": float(spearmanr(va, vp.reindex(va.index)).correlation),
           "mpg_mae": float((p["MPG"] - a["MPG"]).abs().mean())}
    for s in SHOWN:
        out[f"{s}_mae"] = float((p[s] - a[s]).abs().mean())
        out[f"{s}_corr"] = float(np.corrcoef(p[s], a[s])[0, 1])
    top = va.rank(ascending=False) <= 100
    out["top100_overlap"] = int(((vp.rank(ascending=False) <= 100) & top).sum())
    return out


def season_check(year: int, logs: pd.DataFrame, prior: pd.DataFrame, history: pd.DataFrame, n_games: float) -> list[dict]:
    cutoff = IM.cutoff_date(logs, n_games)
    before = logs[logs["GAME_DATE"] < cutoff] if cutoff is not None else logs
    actual = actual_lines(before)
    actual = actual[(actual["GP"] >= MIN_GP) & (actual["MPG"] >= MIN_MPG)]
    rows = [score(actual, projected_lines(prior), "preseason"), score(actual, last_season_lines(history, year), "last season")]
    for r in rows:
        r["season"] = year
    return rows


def main() -> None:
    import project as P

    os.makedirs(RESULTS, exist_ok=True)
    history = P.load_history()
    logs_now = load_gamelogs([CURRENT_YEAR])
    team_games = logs_now.groupby("TEAM_ABBREVIATION")["GAME_ID"].nunique()
    n_games = float(team_games.mean())
    as_of = logs_now["GAME_DATE"].max()

    # This season.
    pre = pd.read_csv("data/processed/projections_preseason.csv")
    actual = actual_lines(logs_now)
    scored = actual[(actual["GP"] >= MIN_GP) & (actual["MPG"] >= MIN_MPG)]
    now = [score(scored, projected_lines(pre), "preseason"), score(scored, last_season_lines(history, CURRENT_YEAR), "last season")]
    for r in now:
        r["season"] = CURRENT_YEAR

    # Past seasons at the same point (average team games played).
    past = []
    for year in IM.SEASONS:
        logs = load_gamelogs([year])
        prior = IM.preseason_prior(year, history, logs)
        past.extend(season_check(year, logs, prior, history, n_games))
    table = pd.DataFrame(now + past)
    cols = ["season", "source", "players", "value_spearman", "top100_overlap", "mpg_mae", "PTS_mae", "REB_mae", "AST_mae",
            "FG3M_mae", "STL_mae", "BLK_mae", "TOV_mae"]
    print(f"As of {as_of}, average team games played {n_games:.1f}; players with {MIN_GP}+ GP and {MIN_MPG:.0f}+ MPG\n")
    print(table[cols].round(3).to_string(index=False))

    # Player detail for this season.
    pv = per_game_value(projected_lines(pre).loc[scored.index.intersection(pre["PLAYER_ID"])])
    av = per_game_value(scored.loc[pv.index])
    detail = scored.loc[pv.index, ["PLAYER_NAME", "TEAM", "GP", "MPG", "PTS", "REB", "AST"]].copy()
    proj = projected_lines(pre)
    detail["PRE_MPG"] = proj.loc[pv.index, "MPG"]
    detail["PRE_PTS"] = proj.loc[pv.index, "PTS"]
    detail["PRE_RANK"] = pv.rank(ascending=False).astype(int)
    detail["ACTUAL_RANK"] = av.rank(ascending=False).astype(int)
    detail["RANK_GAP"] = detail["PRE_RANK"] - detail["ACTUAL_RANK"]
    detail.sort_values("ACTUAL_RANK").to_csv(os.path.join(RESULTS, "preseason_accuracy_players.csv"))
    pd.set_option("display.width", 200)
    show = ["PLAYER_NAME", "TEAM", "GP", "PRE_MPG", "MPG", "PRE_PTS", "PTS", "PRE_RANK", "ACTUAL_RANK"]
    top = detail[(detail["PRE_RANK"] <= 150) | (detail["ACTUAL_RANK"] <= 150)]
    print("\nOutperforming preseason (per-game rank, among top 150 either way):")
    print(top.sort_values("RANK_GAP", ascending=False).head(12)[show].round(1).to_string(index=False))
    print("\nUnderperforming preseason:")
    print(top.sort_values("RANK_GAP").head(12)[show].round(1).to_string(index=False))
    top50 = detail[detail["PRE_RANK"] <= 50]
    print(f"\nPreseason top 50: median actual rank {top50['ACTUAL_RANK'].median():.0f}; "
          f"{int((top50['ACTUAL_RANK'] <= 50).sum())} still top 50, {int((top50['ACTUAL_RANK'] <= 100).sum())} top 100")

    # Availability: games played so far vs preseason expected share.
    pre_i = pre.set_index("PLAYER_ID")
    played = actual["GP"].reindex(pre_i.index).fillna(0)
    team_n = pre_i["TEAM_ABBREVIATION"].map(team_games)
    expected = pre_i["PROJECTED_GP"] / 82 * team_n
    reg = pre_i["PROJECTED_MPG"] >= 24
    avail = {"starters_expected_games": float(expected[reg].mean()), "starters_actual_games": float(played[reg].mean()),
             "starters_mae": float((expected[reg] - played[reg]).abs().mean())}
    print(f"\nGames so far, preseason 24+ MPG players: expected {avail['starters_expected_games']:.1f}, "
          f"played {avail['starters_actual_games']:.1f}, average miss {avail['starters_mae']:.1f}")

    with open(os.path.join(RESULTS, "preseason_accuracy.json"), "w") as f:
        json.dump({"as_of": str(as_of), "team_games": n_games, "table": table.to_dict("records"),
                   "availability": avail}, f, indent=2, default=str)


if __name__ == "__main__":
    main()
