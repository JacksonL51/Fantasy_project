"""Compare our rankings and projections with ESPN's.

Read-only analysis. ESPN's fantasy basketball player feed (undocumented, the same kind of
endpoint as the injury feed; the user chose it) gives, per player:
- draftRanksByRankType.ROTO.rank: ESPN's preseason category-league draft rank;
- stats id "102027": ESPN's 2026-27 season projection (per game in averageStats; GP in
  stats["42"]). Whether ESPN updates it in-season is not documented.
- stats id "002027": actual 2026-27 stats so far (used only to cross-check our game logs).
Stat ids (decoded against our game logs): 0 PTS, 1 BLK, 2 STL, 3 AST, 6 or 30 REB, 11 TOV,
13 FGM, 14 FGA, 15 FTM, 16 FTA, 17 3PM, 28 MPG, 40 minutes, 42 games.

Tests:
1. Preseason accuracy so far: our preseason rank vs ESPN's preseason Roto rank, each against
   actual value over the games played (per game, our 9-category formula; players with 5+
   games and 10+ MPG, ranked by both).
2. Current projections: ESPN's season projection vs our Current view, both scored with our
   9-category formula (whole season, games weighted as in rankings.py): rank agreement,
   per-stat differences, biggest disagreements.

The raw feed is saved to data/raw/espn/players_<date>.json (git-ignored); pass --cached to
reuse the latest file instead of fetching. Results: analysis/results/espn_compare*.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import warnings
from datetime import date

import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
sys.path.insert(0, "analysis")

from gamelogs import load_gamelogs  # noqa: E402
from injuries import normalize_name  # noqa: E402
from preseason_accuracy import MIN_GP, MIN_MPG, STATS, actual_lines, per_game_value  # noqa: E402
from rankings import rank_players  # noqa: E402

FEED = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/2027/segments/0/leaguedefaults/1"
RAW_DIR = os.path.join("data", "raw", "espn")
RESULTS = os.path.join("analysis", "results")
STAT_IDS = {"PTS": "0", "BLK": "1", "STL": "2", "AST": "3", "TOV": "11", "FGM": "13", "FGA": "14",
            "FTM": "15", "FTA": "16", "FG3M": "17"}


def fetch(cached: bool) -> dict:
    if cached:
        latest = sorted(glob.glob(os.path.join(RAW_DIR, "players_*.json")))[-1]
        with open(latest) as f:
            return json.load(f)
    headers = {
        "User-Agent": "nba-fantasy-projections/1.0",
        "Accept": "application/json",
        "X-Fantasy-Filter": json.dumps({"players": {"limit": 1200, "sortPercOwned": {"sortPriority": 1, "sortAsc": False}}}),
    }
    r = requests.get(FEED, params={"view": "kona_player_info"}, headers=headers, timeout=90)
    r.raise_for_status()
    data = r.json()
    os.makedirs(RAW_DIR, exist_ok=True)
    with open(os.path.join(RAW_DIR, f"players_{date.today().isoformat()}.json"), "w") as f:
        json.dump(data, f)
    return data


def parse(data: dict) -> pd.DataFrame:
    rows = []
    for entry in data["players"]:
        p = entry["player"]
        proj = next((s for s in p.get("stats", []) if s.get("id") == "102027"), None)
        row = {"ESPN_ID": p["id"], "NAME": p["fullName"],
               "ESPN_ROTO_RANK": (p.get("draftRanksByRankType") or {}).get("ROTO", {}).get("rank")}
        if proj and proj.get("averageStats"):
            avg = proj["averageStats"]
            for stat, sid in STAT_IDS.items():
                row[stat] = avg.get(sid, 0.0)
            row["REB"] = avg.get("6", avg.get("30", 0.0))
            row["MPG"] = avg.get("28", proj["stats"].get("40", 0) / max(proj["stats"].get("42", 1), 1))
            row["GP"] = proj["stats"].get("42", np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["ESPN_ROTO_RANK"] = pd.to_numeric(df["ESPN_ROTO_RANK"], errors="coerce").where(lambda r: r > 0)
    return df


def match_ids(espn: pd.DataFrame, ours: pd.DataFrame) -> pd.Series:
    """Our PLAYER_ID for each ESPN row by normalized name (unique names only)."""
    keyed = ours.assign(KEY=ours["PLAYER_NAME"].map(normalize_name)).drop_duplicates("PLAYER_ID")
    counts = keyed["KEY"].value_counts()
    lookup = keyed[keyed["KEY"].map(counts) == 1].set_index("KEY")["PLAYER_ID"]
    return espn["NAME"].map(normalize_name).map(lookup)


def season_value(lines: pd.DataFrame) -> pd.Series:
    """Whole-season value with our formula: per-game lines x GP (rankings.py GP weighting)."""
    frame = pd.DataFrame({"PLAYER_ID": lines.index, "PLAYER_NAME": "", "TEAM_ABBREVIATION": ""})
    for s in STATS:
        frame[f"TOTAL_{s}"] = lines[s].to_numpy() * lines["GP"].to_numpy()
    frame["PROJECTED_GP"] = lines["GP"].to_numpy()
    frame["PROJECTED_SEASON_MIN"] = (lines["MPG"] * lines["GP"]).to_numpy()
    return rank_players(frame).set_index("PLAYER_ID")["VALUE"]


def main() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    espn = parse(fetch("--cached" in sys.argv))
    current = pd.read_csv("data/processed/projections_by_team.csv")
    preseason = pd.read_csv("data/processed/player_rankings_preseason.csv")
    ours_names = pd.concat([current[["PLAYER_ID", "PLAYER_NAME"]], preseason[["PLAYER_ID", "PLAYER_NAME"]]])
    espn["PLAYER_ID"] = match_ids(espn, ours_names)
    matched = espn.dropna(subset=["PLAYER_ID"]).astype({"PLAYER_ID": "int64"}).drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")
    print(f"ESPN players: {len(espn)}, with a projection: {int(espn['PTS'].notna().sum())}, "
          f"preseason Roto rank: {int(espn['ESPN_ROTO_RANK'].notna().sum())}, matched to ours: {len(matched)}")

    # 1. Preseason ranks vs actual per-game value so far.
    logs = load_gamelogs([2027])
    actual = actual_lines(logs)
    scored = actual[(actual["GP"] >= MIN_GP) & (actual["MPG"] >= MIN_MPG)]
    actual_value = per_game_value(scored)
    our_pre = preseason.set_index("PLAYER_ID")["RANK"]
    common = actual_value.index.intersection(our_pre.index).intersection(matched["ESPN_ROTO_RANK"].dropna().index)
    av = actual_value.loc[common]
    pre = {
        "ours": float(spearmanr(-our_pre.loc[common], av).correlation),
        "espn": float(spearmanr(-matched.loc[common, "ESPN_ROTO_RANK"], av).correlation),
        "players": int(len(common)),
    }
    # Top-150 by either preseason board: how many are top 150 on actual value so far.
    actual_rank = av.rank(ascending=False)
    our_rank_c, espn_rank_c = our_pre.loc[common].rank(), matched.loc[common, "ESPN_ROTO_RANK"].rank()
    for label, ranks in (("ours", our_rank_c), ("espn", espn_rank_c)):
        top = ranks <= 100
        pre[f"{label}_top100_hits"] = int((actual_rank[top] <= 100).sum())
        pre[f"{label}_top100_median_actual"] = float(actual_rank[top].median())
    print(f"\n1. Preseason boards vs actual per-game value so far ({pre['players']} players ranked by both, "
          f"{MIN_GP}+ GP, {MIN_MPG:.0f}+ MPG):")
    print(f"   rank correlation: ours {pre['ours']:.3f}, ESPN Roto {pre['espn']:.3f}")
    print(f"   of each board's top 100 (within this group), still top 100 on actual play: "
          f"ours {pre['ours_top100_hits']}, ESPN {pre['espn_top100_hits']}")

    # 1b. Stat lines vs actual so far: ESPN's season projection (which looks partly updated
    #     in-season: Lendeborg and Acuff are near their new minutes) vs our preseason lines.
    from preseason_accuracy import projected_lines

    pre_lines = projected_lines(pd.read_csv("data/processed/projections_preseason.csv"))
    e_lines = matched.dropna(subset=["PTS"])
    ids_b = scored.index.intersection(e_lines.index).intersection(pre_lines.index)
    a = scored.loc[ids_b]
    av_b = per_game_value(a)
    stat_check = {}
    for label, lines in (("espn_projection", e_lines.loc[ids_b]), ("our_preseason", pre_lines.loc[ids_b])):
        row = {"value_spearman": float(spearmanr(per_game_value(lines).reindex(av_b.index), av_b).correlation),
               "MPG_mae": float((lines["MPG"] - a["MPG"]).abs().mean())}
        for s in ["PTS", "REB", "AST", "STL", "BLK", "TOV", "FG3M"]:
            row[f"{s}_mae"] = float((lines[s] - a[s]).abs().mean())
        for name, made, att in (("FG%", "FGM", "FGA"), ("FT%", "FTM", "FTA")):
            row[f"{name}_mae"] = float(((lines[made] / lines[att] - a[made] / a[att]).abs() * 100).mean())
        stat_check[label] = row
    print(f"\n1b. Per-game lines vs actual so far ({len(ids_b)} players): ESPN season projection vs our preseason")
    print(pd.DataFrame(stat_check).round(3).to_string())

    # 2. Current projections head to head.
    ours = current.set_index("PLAYER_ID")
    ours_lines = pd.DataFrame({s: ours[f"PROJ_{s}"] for s in STATS})
    ours_lines["MPG"], ours_lines["GP"] = ours["PROJECTED_MPG"], ours["PROJECTED_GP"]
    espn_lines = matched.dropna(subset=["PTS"])[STATS + ["MPG", "GP"]]
    ids = ours_lines.index.intersection(espn_lines.index)
    ids = ids[(ours_lines.loc[ids, "MPG"] >= 10) | (espn_lines.loc[ids, "MPG"] >= 10)]
    ov, ev = season_value(ours_lines.loc[ids]), season_value(espn_lines.loc[ids])
    opg, epg = per_game_value(ours_lines.loc[ids]), per_game_value(espn_lines.loc[ids])
    o_rank, e_rank = ov.rank(ascending=False), ev.reindex(ov.index).rank(ascending=False)
    head = {
        "players": int(len(ids)),
        "season_value_spearman": float(spearmanr(ov, ev.reindex(ov.index)).correlation),
        "per_game_value_spearman": float(spearmanr(opg, epg.reindex(opg.index)).correlation),
        "top100_overlap": int(((o_rank <= 100) & (e_rank <= 100)).sum()),
        "top50_overlap": int(((o_rank <= 50) & (e_rank <= 50)).sum()),
    }
    diffs = {}
    top200 = ids[(o_rank.reindex(ids) <= 200) | (e_rank.reindex(ids) <= 200)]
    for s in ["MPG", "GP", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FG3M"]:
        d = ours_lines.loc[top200, s] - espn_lines.loc[top200, s]
        diffs[s] = {"ours_minus_espn_mean": float(d.mean()), "mean_abs_diff": float(d.abs().mean())}
    for label, made, att in (("FG%", "FGM", "FGA"), ("FT%", "FTM", "FTA")):
        d = (ours_lines.loc[top200, made] / ours_lines.loc[top200, att] - espn_lines.loc[top200, made] / espn_lines.loc[top200, att]) * 100
        diffs[label] = {"ours_minus_espn_mean": float(d.mean()), "mean_abs_diff": float(d.abs().mean())}
    print(f"\n2. Current projections, ours vs ESPN's season projection ({head['players']} players, either 10+ MPG):")
    print(f"   whole-season value rank correlation {head['season_value_spearman']:.3f}, "
          f"per-game {head['per_game_value_spearman']:.3f}; top-50 overlap {head['top50_overlap']}, "
          f"top-100 overlap {head['top100_overlap']}")
    print("   per-stat, players top 200 on either side (ours minus ESPN: average, average size):")
    for s, v in diffs.items():
        print(f"     {s:5s} {v['ours_minus_espn_mean']:+.2f}  {v['mean_abs_diff']:.2f}")

    names = ours["PLAYER_NAME"]
    table = pd.DataFrame({
        "PLAYER": names.reindex(ids), "TEAM": ours["TEAM_ABBREVIATION"].reindex(ids),
        "OUR_RANK": o_rank.reindex(ids), "ESPN_RANK": e_rank.reindex(ids),
        "OUR_GP": ours_lines.loc[ids, "GP"], "ESPN_GP": espn_lines.loc[ids, "GP"],
        "OUR_MPG": ours_lines.loc[ids, "MPG"], "ESPN_MPG": espn_lines.loc[ids, "MPG"],
        "OUR_PTS": ours_lines.loc[ids, "PTS"], "ESPN_PTS": espn_lines.loc[ids, "PTS"],
    })
    table["GAP"] = table["ESPN_RANK"] - table["OUR_RANK"]
    table.sort_values("OUR_RANK").to_csv(os.path.join(RESULTS, "espn_compare_players.csv"))
    pd.set_option("display.width", 200)
    near = table[(table["OUR_RANK"] <= 150) | (table["ESPN_RANK"] <= 150)]
    print("\n   We rank higher than ESPN:")
    print(near.sort_values("GAP", ascending=False).head(12).round(1).to_string(index=False))
    print("\n   ESPN ranks higher than us:")
    print(near.sort_values("GAP").head(12).round(1).to_string(index=False))

    with open(os.path.join(RESULTS, "espn_compare.json"), "w") as f:
        json.dump({"preseason_vs_actual": pre, "lines_vs_actual": stat_check,
                   "current_head_to_head": head, "stat_diffs": diffs}, f, indent=2)


if __name__ == "__main__":
    main()
