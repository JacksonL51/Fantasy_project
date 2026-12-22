import type { League } from "../api/client";

export type Team = { id: number | null; name: string; league_size: number; roster: number[] };
export type TeamChanges = Partial<Pick<Team, "league_size" | "roster">>;
export type Draft = { selected: boolean; team: Team };

export const ROSTER_SIZE = 13; // the server enforces the same limit

/** Add players once each, up to a full roster. */
export const addToRoster = (roster: number[], ids: number[]): number[] =>
  [...new Set([...roster, ...ids])].slice(0, Math.max(ROSTER_SIZE, roster.length));

export const changeTeam = (league: League, id: number, changes: TeamChanges): League => ({
  ...league,
  teams: league.teams.map((team) => (team.id === id ? { ...team, ...changes } : team)),
});

/** The unsaved team kept in the browser, or null if there's none or it can't be read. */
export function readDraft(text: string | null): Draft | null {
  try {
    const { selected, team } = JSON.parse(text ?? "null");
    if (typeof team.name !== "string" || !Number.isInteger(team.league_size)) return null;
    if (!Array.isArray(team.roster) || !team.roster.every(Number.isInteger)) return null;
    return {
      selected: Boolean(selected),
      team: { id: null, name: team.name, league_size: team.league_size, roster: addToRoster([], team.roster) },
    };
  } catch {
    return null;
  }
}
