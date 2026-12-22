import { useDeferredValue, useEffect, useMemo, useRef, useState } from "react";
import { useMeta, usePlayers, useRookieDetails, type View } from "../api/client";
import { Message } from "../components/Message";
import { Segmented } from "../components/Segmented";
import { TeamFilter } from "../components/TeamFilter";
import { useTeams } from "../teams/teams";
import { useUrl } from "../url";
import { CollegeTable } from "./CollegeTable";
import styles from "./PlayersPage.module.css";
import { PlayerTable } from "./PlayerTable";
import {
  filterPlayers,
  nextSort,
  sortFromParam,
  sortPlayers,
  sortToParam,
  type Mode,
  type SortKey,
} from "./table";

const VIEWS: { value: View; label: string; title: string }[] = [
  {
    value: "current",
    label: "Current",
    title: "Games played so far, plus a projection of the rest with today's injuries",
  },
  {
    value: "preseason",
    label: "Preseason",
    title: "A full 82 games, minus injuries known heading into the season",
  },
];
export const MODES: { value: Mode; label: string }[] = [
  { value: "per_game", label: "Per game" },
  { value: "totals", label: "Season totals" },
];
type Draft = "" | "drafted" | "undrafted";
const DRAFT: { value: Draft; label: string }[] = [
  { value: "", label: "All" },
  { value: "drafted", label: "Drafted" },
  { value: "undrafted", label: "Undrafted" },
];

/**
 * The Rankings page, and the Rookies page with `rookies`. The view, filters and sort live in
 * the address, so reload, Back and bookmarks keep them.
 */
export function PlayersPage({ rookies = false }: { rookies?: boolean }) {
  const [params, setUrl] = useUrl();
  const view: View = params.get("view") === "preseason" ? "preseason" : "current";
  const mode: Mode = params.get("stats") === "totals" ? "totals" : "per_game";
  const college = rookies && params.get("stats") === "college";
  const colors = params.get("colors") !== "off";
  const teamParam = params.get("team") ?? "";
  const teams = useMemo(() => teamParam.split(",").filter(Boolean), [teamParam]);
  const drafted = DRAFT.find((d) => d.value === params.get("draft"))?.value ?? "";
  const sortParam = params.get("sort");
  const sort = useMemo(() => sortFromParam(sortParam), [sortParam]);

  function set(name: string, value: string, replace = false) {
    setUrl({ [name]: value }, replace);
    window.scrollTo(0, 0);
  }
  const [search, setSearch] = useSearchText(params.get("q") ?? "", (text) => set("q", text, true));

  const meta = useMeta();
  const list = usePlayers(view);
  const details = useRookieDetails(rookies);
  const { team: myTeam } = useTeams();
  const mine = useMemo(() => new Set(myTeam?.roster), [myTeam?.roster]);

  const everyone = list.data?.players;
  const pool = useMemo(
    () => (rookies ? everyone?.filter((p) => p.is_rookie) : everyone),
    [everyone, rookies],
  );
  const poolTeams = useMemo(() => [...new Set(pool?.map((p) => p.team))].sort(), [pool]);
  const needle = useDeferredValue(search);
  const shown = useMemo(() => {
    const matching = filterPlayers(pool ?? [], needle, teams).filter(
      (p) => !rookies || !drafted || (p.draft_pick !== null) === (drafted === "drafted"),
    );
    return sortPlayers(matching, sort, mode);
  }, [pool, needle, teams, rookies, drafted, sort, mode]);

  const title = rookies ? "Rookies" : "Rankings";
  const error = meta.error ?? list.error;
  if (error && !(meta.data && pool)) {
    return (
      <Message title={`${title} can't load`} text={error.message}>
        <button
          type="button"
          className="button"
          onClick={() => {
            meta.refetch();
            list.refetch();
          }}
        >
          Try again
        </button>
        {view === "preseason" && (
          <button type="button" className="button" onClick={() => set("view", "")}>
            Show current
          </button>
        )}
      </Message>
    );
  }
  if (!meta.data || !pool) return <p className="page message">Loading projections</p>;

  const views = VIEWS.filter((v) => v.value === "current" || meta.data.views.includes(v.value));
  const sortOptions: [SortKey, string][] = [
    ["rank", "Rank"],
    ["name", "Name"],
    ["value", "Value"],
    ["gp", "GP"],
    ["mpg", "MPG"],
    ...meta.data.categories.map((c): [SortKey, string] => [c.key, c.short_label]),
  ];
  const noun = rookies ? "rookies" : "players";
  const stats = [...MODES, { value: "college" as const, label: "Draft and college" }];

  return (
    <div className={rookies ? `${styles.page} ${styles.rookies}` : styles.page}>
      <h1 className="visually-hidden">{title}</h1>
      <div className={styles.tools}>
        <div className={`page ${styles.toolsInner}`}>
          {views.length > 1 && (
            <Segmented
              label="Projections"
              options={views}
              value={view}
              onChange={(v) => set("view", v === "current" ? "" : v)}
            />
          )}
          <Segmented
            label="Stats"
            options={rookies ? stats : MODES}
            value={college ? "college" : mode}
            onChange={(m) => set("stats", m === "per_game" ? "" : m)}
          />
          {rookies && (
            <select
              className="field"
              aria-label="Draft"
              value={drafted}
              onChange={(e) => set("draft", e.target.value)}
            >
              {DRAFT.map((d) => (
                <option key={d.value} value={d.value}>
                  {d.value ? d.label : "All rookies"}
                </option>
              ))}
            </select>
          )}
          <TeamFilter
            teams={poolTeams}
            chosen={teams}
            onChange={(next) => set("team", next.join(","))}
          />
          {!college && (
            <span className={styles.phoneSort}>
              <select
                className="field"
                aria-label="Sort by"
                value={sort.key}
                onChange={(e) => set("sort", sortToParam(nextSort(sort, e.target.value as SortKey)))}
              >
                {sortOptions.map(([key, label]) => (
                  <option key={key} value={key}>
                    Sort: {label}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="button"
                onClick={() => set("sort", sortToParam(nextSort(sort, sort.key)))}
              >
                Reverse
              </button>
            </span>
          )}
          <input
            className={`field ${styles.search}`}
            type="search"
            placeholder="Filter by name"
            aria-label="Filter by name"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          {!college && (
            <label className={styles.colors}>
              <input
                type="checkbox"
                checked={colors}
                onChange={(e) => set("colors", e.target.checked ? "" : "off")}
              />
              Colors
            </label>
          )}
          <span className={styles.count} role="status">
            {shown.length === pool.length
              ? `${pool.length} ${noun}`
              : `${shown.length} of ${pool.length} ${noun}`}
          </span>
        </div>
      </div>

      <div className="page" aria-busy={list.isPlaceholderData}>
        {error && (
          <p className="notice" role="alert">
            These may be out of date. {error.message}
          </p>
        )}
        {college ? (
          <>
            {details.error && (
              <p className="notice" role="alert">
                Draft and college details can't load. {details.error.message}
              </p>
            )}
            <CollegeTable
              players={shown}
              details={details.data ?? []}
              sort={params.get("college_sort") ?? "rank"}
              onSort={(next) => set("college_sort", next === "rank" ? "" : next)}
            />
          </>
        ) : (
          <PlayerTable
            caption={rookies ? "Rookie projections" : "Player rankings"}
            players={shown}
            meta={meta.data}
            mode={mode}
            sort={sort}
            colors={colors}
            mine={mine}
            myTeam={myTeam?.name}
            onSort={(key) => set("sort", sortToParam(nextSort(sort, key)))}
          />
        )}
        {shown.length === 0 && (
          <div className={styles.empty}>
            <p>No {noun} match.</p>
            <button
              type="button"
              className="button"
              onClick={() => {
                setSearch("");
                setUrl({ q: "", team: "", draft: "" });
              }}
            >
              Clear filters
            </button>
          </div>
        )}
        <footer className={styles.notes}>
          {view === "preseason" && <p>{list.data?.as_of}.</p>}
          {college && <p>College numbers are per game in the final college season (Bart Torvik).</p>}
          {colors && !college && (
            <p>
              Blue is a strength and red is a weakness, compared with{" "}
              {rookies ? "every player" : "players"} projected for 500+ minutes. For turnovers, blue
              means fewer.
            </p>
          )}
          {!college && myTeam && mine.size > 0 && (
            <p>Amber names are on your team, {myTeam.name}.</p>
          )}
          {rookies ? <RookieNotes /> : <RankingNotes />}
        </footer>
      </div>
    </div>
  );
}

function RankingNotes() {
  return (
    <details>
      <summary>How these numbers are made</summary>
      <ul>
        <li>
          <b>Value</b> adds up all 9 categories. A player's worst category counts less the stronger
          they are elsewhere.
        </li>
        <li>
          <b>Current</b> covers the whole season: games already played count as they happened, and
          the rest blend the preseason projection with this season's minutes and stats, minus known
          injury absences.
        </li>
        <li>
          <b>Preseason</b> covers 82 games, minus injuries known heading into the season. Those come
          from who missed their team's opening games, so it uses hindsight.
        </li>
        <li>
          <b>Rookies</b> are projected from draft pick, age, college stats, height and how much room
          their team has.
        </li>
        <li>
          <b>Players back after years away</b> get replacement-level stats. Players out for the
          season are left out.
        </li>
      </ul>
    </details>
  );
}

function RookieNotes() {
  return (
    <details>
      <summary>How rookie projections are made</summary>
      <ul>
        <li>
          <b>Stats per minute</b> come from draft pick, age, height and the final college season.
          Players without college data lean on pick, age and height.
        </li>
        <li>
          <b>Minutes and games</b> come from draft pick, age and how much room the team has: how much
          of last season's playing time left, and how good and busy the returning players are.
        </li>
        <li>
          <b>Current</b> then blends in this season's games so far. <b>Preseason</b> doesn't.
        </li>
      </ul>
    </details>
  );
}

/**
 * The search box's text. It's kept here as well as in the address, because a text box that
 * waits for the address to change can drop letters.
 */
function useSearchText(saved: string, save: (text: string) => void) {
  const [text, setText] = useState(saved);
  const lastSaved = useRef(saved);
  useEffect(() => {
    if (saved !== lastSaved.current) {
      lastSaved.current = saved; // changed by Back, Forward or a link
      setText(saved);
    }
  }, [saved]);
  function change(next: string) {
    setText(next);
    lastSaved.current = next;
    save(next);
  }
  return [text, change] as const;
}
