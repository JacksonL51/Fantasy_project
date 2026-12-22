import { describe, expect, it } from "vitest";
import type { Player } from "../api/client";
import { strength, strengthText } from "../components/strength";
import {
  DEFAULT_SORT,
  filterPlayers,
  formatCategory,
  nextSort,
  sortFromParam,
  sortPlayers,
  sortToParam,
  type SortKey,
} from "./table";

function player(rank: number, name: string, team: string, pts: number, total: number): Player {
  const stats = { PTS: pts, FG3M: 1, REB: 1, AST: 1, STL: 1, BLK: 1, TOV: 1, FG: 50, FT: 80 };
  return {
    id: rank, rank, name, team, note: "", injury: null, is_rookie: false, draft_pick: null,
    value: 20 - rank, gp: 70, mpg: 30,
    per_game: stats, totals: { ...stats, PTS: total }, scores: { ...stats, PTS: pts / 10, TOV: -1.5 },
  };
}
const players = [
  player(1, "Nikola Jokić", "DEN", 24, 1700),
  player(2, "Luka Dončić", "LAL", 34, 1600),
  player(3, "Jamal Murray", "DEN", 24, 1800),
];
const names = (list: Player[]) => list.map((p) => p.name.split(" ")[1]);

describe("search and filter", () => {
  it("ignores accents, case and outer spaces", () => {
    expect(names(filterPlayers(players, " JOKIC ", []))).toEqual(["Jokić"]);
    expect(names(filterPlayers(players, "dončić", []))).toEqual(["Dončić"]);
  });
  it("combines search and team", () => {
    expect(names(filterPlayers(players, "", ["DEN"]))).toEqual(["Jokić", "Murray"]);
    expect(filterPlayers(players, "", ["DEN", "LAL"])).toHaveLength(3);
    expect(filterPlayers(players, "luka", ["DEN"])).toEqual([]);
  });
});

describe("sorting", () => {
  const sorted = (key: SortKey, descending: boolean, mode: "per_game" | "totals" = "per_game") =>
    names(sortPlayers(players, { key, descending }, mode));
  it("keeps ties in rank order both ways", () => {
    expect(sorted("PTS", true)).toEqual(["Dončić", "Jokić", "Murray"]);
    expect(sorted("PTS", false)).toEqual(["Jokić", "Murray", "Dončić"]);
  });
  it("follows the stats shown", () => {
    expect(sorted("PTS", true, "totals")).toEqual(["Murray", "Jokić", "Dončić"]);
  });
  it("starts a new column at its natural order and flips the same one", () => {
    expect(nextSort(DEFAULT_SORT, "PTS")).toEqual({ key: "PTS", descending: true });
    expect(nextSort(DEFAULT_SORT, "name")).toEqual({ key: "name", descending: false });
    expect(nextSort(DEFAULT_SORT, "value")).toEqual({ key: "value", descending: false });
  });
  it("survives a trip through the address", () => {
    for (const key of ["rank", "name", "value", "TOV"] as const)
      for (const descending of [true, false])
        expect(sortFromParam(sortToParam({ key, descending }))).toEqual({ key, descending });
    expect(sortFromParam("nonsense")).toEqual(DEFAULT_SORT);
    expect(sortFromParam(null)).toEqual(DEFAULT_SORT);
  });
});

describe("display", () => {
  const bands = { tint_light_from: 1, tint_strong_from: 2 };
  it("tints at the same edges as the Python app", () => {
    expect([2, 1.99, 0.99, -0.99, -1, -2].map((z) => strength(z, bands))).toEqual([
      "goodStrong", "goodLight", null, null, "badLight", "badStrong",
    ]);
  });
  it("says the colors in words", () => {
    const categories = [{ key: "PTS", label: "PTS" }, { key: "TOV", label: "TOV" }] as const;
    expect(strengthText(players[0].scores, [...categories], bands)).toBe("Strong: PTS. Weak: TOV.");
  });
  it("formats totals without decimals, except percentages", () => {
    expect(formatCategory(1712, false, "totals")).toBe("1,712");
    expect(formatCategory(48.26, true, "totals")).toBe("48.3");
    expect(formatCategory(8, false, "per_game")).toBe("8.0");
  });
});
