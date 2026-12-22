import type { Category, Player } from "../api/client";

export type Mode = "per_game" | "totals";
export type SortKey = "rank" | "name" | "value" | "gp" | "mpg" | Category;
export type Sort = { key: SortKey; descending: boolean };

export const DEFAULT_SORT: Sort = { key: "value", descending: true };
const CATEGORIES: Category[] = ["PTS", "FG3M", "REB", "AST", "STL", "BLK", "TOV", "FG", "FT"];
const SORT_KEYS: SortKey[] = ["rank", "name", "value", "gp", "mpg", ...CATEGORIES];

/** Lowercase without accents, so "jokic" finds "Jokić". */
export const plainText = (text: string) =>
  text.normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase();

/** The sorted column flips its order; a new one starts at A-Z, rank 1 or the highest stat. */
export const nextSort = (current: Sort, key: SortKey): Sort =>
  key === current.key
    ? { key, descending: !current.descending }
    : { key, descending: key !== "rank" && key !== "name" };

export function filterPlayers(players: Player[], search: string, teams: string[]): Player[] {
  const needle = plainText(search.trim());
  return players.filter(
    (p) => (!teams.length || teams.includes(p.team)) && (!needle || plainText(p.name).includes(needle)),
  );
}

function sortValue(player: Player, key: SortKey, mode: Mode): number | string {
  if (key === "name") return plainText(player.name);
  if (key === "rank" || key === "value" || key === "gp" || key === "mpg") return player[key];
  return player[mode][key];
}

/** Ties stay in rank order, whichever way the column is sorted. */
export function sortPlayers(players: Player[], sort: Sort, mode: Mode): Player[] {
  const direction = sort.descending ? -1 : 1;
  return [...players].sort((a, b) => {
    const x = sortValue(a, sort.key, mode);
    const y = sortValue(b, sort.key, mode);
    return x === y ? a.rank - b.rank : x < y ? -direction : direction;
  });
}

/** Sort in the address: "PTS" is that column's first-click order, "-PTS" the reverse. */
export function sortToParam(sort: Sort): string {
  const natural = sort.key !== "rank" && sort.key !== "name";
  return `${sort.descending === natural ? "" : "-"}${sort.key}`;
}

export function sortFromParam(param: string | null): Sort {
  const reversed = param?.startsWith("-") ?? false;
  const key = SORT_KEYS.find((k) => k === param?.replace(/^-/, ""));
  if (!key) return DEFAULT_SORT;
  const natural = key !== "rank" && key !== "name";
  return { key, descending: natural !== reversed };
}

const whole = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 0,
  signDisplay: "negative", // no "-0"
});

export const formatCategory = (value: number, isPercent: boolean, mode: Mode) =>
  isPercent || mode === "per_game"
    ? value.toFixed(1).replace("-0.0", "0.0")
    : whole.format(value);
