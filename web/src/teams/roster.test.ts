import { describe, expect, it } from "vitest";
import { inches } from "../players/CollegeTable";
import { idsFromParam } from "../url";
import { addToRoster, readDraft } from "./roster";

describe("rosters", () => {
  it("adds each player once and stops at 13", () => {
    expect(addToRoster([1, 2], [2, 3])).toEqual([1, 2, 3]);
    const twelve = Array.from({ length: 12 }, (_, i) => i);
    expect(addToRoster(twelve, [20, 21])).toEqual([...twelve, 20]);
  });
  it("reads back an unsaved team and ignores anything broken", () => {
    const team = { id: null, name: "", league_size: 12, roster: [5, 5] };
    expect(readDraft(JSON.stringify({ selected: true, team }))).toEqual({
      selected: true,
      team: { ...team, roster: [5] },
    });
    for (const bad of [null, "", "{", "{}", '{"team":{"name":"A","league_size":10,"roster":["x"]}}'])
      expect(readDraft(bad)).toBeNull();
  });
});

it("reads player IDs from an address", () => {
  expect(idsFromParam("3,5,3,x,-1,")).toEqual([3, 5]);
  expect(idsFromParam(null)).toEqual([]);
});

it("sorts heights by size", () => {
  expect(inches(`6'10"`)).toBe(82);
  expect(inches(null)).toBeNull();
});
