import { useEffect, useState, type ReactNode } from "react";
import {
  useMeta,
  useOutForSeason,
  usePlayers,
  useTeamAnalysis,
  type Meta,
  type Player,
  type TeamAnalysis,
} from "../../api/client";
import { Bar } from "../../components/Bar";
import { Message } from "../../components/Message";
import { Segmented } from "../../components/Segmented";
import { PlayerPicker } from "../../players/PlayerPicker";
import { MODES } from "../../players/PlayersPage";
import { PlayerTable } from "../../players/PlayerTable";
import { formatCategory, type Mode } from "../../players/table";
import { addToRoster, type Team } from "../../teams/roster";
import { TeamSelect } from "../../teams/TeamSelect";
import { useTeams } from "../../teams/teams";
import { useUrl } from "../../url";
import styles from "./MyTeam.module.css";

export function MyTeam() {
  const teams = useTeams();
  const meta = useMeta();
  const list = usePlayers("current");
  const error = teams.error ?? meta.error ?? list.error;
  const players = list.data?.players;

  if (!teams.league || !meta.data || !players) {
    return error ? (
      <Message title="My Team can't load" text={error.message}>
        <button
          type="button"
          className="button"
          onClick={() => {
            teams.retry();
            meta.refetch();
            list.refetch();
          }}
        >
          Try again
        </button>
      </Message>
    ) : (
      <p className="page message">Loading your teams</p>
    );
  }
  const { team, league } = teams;
  return (
    <div className="page">
      <h1 className="visually-hidden">My Team</h1>
      {error && (
        <p className={`notice ${styles.topNotice}`} role="alert">
          These may be out of date. {error.message}
        </p>
      )}
      {league.problem && (
        <p className={`notice ${styles.topNotice}`} role="alert">
          {league.problem}
        </p>
      )}
      {team ? (
        <TeamEditor team={team} players={players} meta={meta.data} />
      ) : (
        <Message
          title="Create your first team"
          text="Add up to 13 players to see your strongest and weakest categories, then try trades against it."
        >
          <button type="button" className="button primary" onClick={teams.startDraft}>
            New team
          </button>
        </Message>
      )}
    </div>
  );
}

function TeamEditor({ team, players, meta }: { team: Team; players: Player[]; meta: Meta }) {
  const { update, removePlayers } = useTeams();
  const [params, setUrl] = useUrl();
  const mode: Mode = params.get("stats") === "totals" ? "totals" : "per_game";
  const roster = players.filter((p) => team.roster.includes(p.id)); // in rank order
  const missing = team.roster.filter((id) => !players.some((p) => p.id === id));
  const full = team.roster.length >= meta.roster_size;

  return (
    <>
      <TeamControls key={team.id ?? "draft"} team={team} meta={meta} />
      {missing.length > 0 && <MissingPlayers ids={missing} />}
      <div className={styles.columns}>
        <section aria-labelledby="add-players">
          <h2 id="add-players">Add players</h2>
          <PlayerPicker
            players={players}
            exclude={team.roster}
            meta={meta}
            full={full ? `Your roster is full at ${meta.roster_size}. Remove a player to add another.` : ""}
            onAdd={(id) => update((t) => ({ roster: addToRoster(t.roster, [id]) }))}
          />
        </section>
        <section aria-labelledby="categories" className={styles.feedback}>
          <h2 id="categories">Categories</h2>
          {roster.length ? (
            <Categories roster={team.roster} meta={meta} mode={mode} />
          ) : (
            <p className="muted">Add your first player to see how the team shapes up.</p>
          )}
        </section>
      </div>
      <section aria-labelledby="roster">
        <div className={styles.rosterHead}>
          <h2 id="roster">
            Roster <span className="muted">{`${team.roster.length} of ${meta.roster_size}`}</span>
          </h2>
          <Segmented
            label="Stats"
            options={MODES}
            value={mode}
            onChange={(m) => setUrl({ stats: m === "per_game" ? "" : m })}
          />
          {team.roster.length > 0 && (
            <button
              type="button"
              className="button"
              onClick={() => removePlayers(team.roster, `Cleared ${team.name}.`)}
            >
              Clear roster
            </button>
          )}
        </div>
        {roster.length > 0 && (
          <PlayerTable
            caption={`${team.name} roster`}
            players={roster}
            meta={meta}
            mode={mode}
            colors
            onRemove={(player) => removePlayers([player.id], `Removed ${player.name}.`)}
          />
        )}
      </section>
      <details className={styles.notes}>
        <summary>How this works</summary>
        <ul>
          <li>
            <b>Per game</b> shows your team as one player: the average of your players' per-game
            lines. <b>Season totals</b> add up their projected seasons, so games played count.
          </li>
          <li>
            <b>FG% and FT%</b> come from the team's total makes and attempts.
          </li>
          <li>
            <b>Score</b> is the average of your players' category scores. 0 is the average player
            projected for 500+ minutes, and above 0 is better, including for turnovers. It isn't a
            comparison with other fantasy teams.
          </li>
        </ul>
      </details>
    </>
  );
}

function TeamControls({ team, meta }: { team: Team; meta: Meta }) {
  const { draft, startDraft, saveDraft, discardDraft, update, rename, deleteTeam } = useTeams();
  const [name, setName] = useState(team.name);
  const [problem, setProblem] = useState("");
  const [saving, setSaving] = useState(false);
  useEffect(() => setName(team.name), [team.name]);
  const unsaved = team.id === null;

  async function commitName() {
    if (name === team.name) return setProblem("");
    try {
      await rename(name);
      setProblem("");
    } catch (error) {
      setProblem((error as Error).message);
    }
  }
  const sizes = Array.from(
    { length: meta.max_league_size - meta.min_league_size + 1 },
    (_, i) => meta.min_league_size + i,
  );
  return (
    <div className={styles.controls}>
      <Labeled text="Team">
        <TeamSelect />
      </Labeled>
      <Labeled text="Team name">
        <input
          className="field"
          value={name}
          maxLength={meta.max_team_name_length}
          aria-invalid={Boolean(problem)}
          aria-describedby={problem ? "name-problem" : undefined}
          onChange={(event) => {
            setName(event.target.value);
            // An unsaved team has nothing to check yet, so keep it in step.
            if (unsaved) void rename(event.target.value);
          }}
          onBlur={() => void commitName()}
          onKeyDown={(event) => {
            if (event.key === "Enter") void commitName();
          }}
        />
      </Labeled>
      <Labeled text="Teams in league">
        <select
          className="field"
          title="Trades and pickups are judged against a league this size"
          value={team.league_size}
          onChange={(event) => {
            const league_size = Number(event.target.value);
            update(() => ({ league_size }));
          }}
        >
          {sizes.map((size) => (
            <option key={size}>{size}</option>
          ))}
        </select>
      </Labeled>
      <div className="buttons">
        {unsaved ? (
          <>
            <button
              type="button"
              className="button primary"
              disabled={saving}
              onClick={async () => {
                setSaving(true);
                try {
                  await saveDraft();
                } catch (error) {
                  setProblem((error as Error).message);
                }
                setSaving(false);
              }}
            >
              Save team
            </button>
            <button type="button" className="button" onClick={discardDraft}>
              Discard
            </button>
          </>
        ) : (
          <>
            <button type="button" className="button" onClick={startDraft}>
              {draft ? "Open unsaved team" : "New team"}
            </button>
            <button type="button" className="button" onClick={deleteTeam}>
              Delete team
            </button>
          </>
        )}
      </div>
      <p className={problem ? styles.problem : "muted"} id="name-problem" role="status">
        {problem ||
          (unsaved
            ? "Not saved yet. It's kept in this browser until you save or discard it."
            : "Changes save automatically.")}
      </p>
    </div>
  );
}

const Labeled = ({ text, children }: { text: string; children: ReactNode }) => (
  <label className={styles.labeled}>
    <span className="muted">{text}</span>
    {children}
  </label>
);

/** Roster players with no projection. They hold a spot but don't count in the numbers. */
function MissingPlayers({ ids }: { ids: number[] }) {
  const { removePlayers } = useTeams();
  const out = useOutForSeason().data;
  return (
    <div className="notice">
      {ids.map((id) => {
        const player = out?.find((p) => p.id === id);
        const name = player?.name ?? `Player ${id}`;
        return (
          <div key={id} className={styles.missing}>
            <span>
              <b>{name}</b> {player ? "is out for the season" : "is no longer in the projections"},
              so they hold a roster spot but don't count here.
            </span>
            <button
              type="button"
              className="button small"
              aria-label={`Remove ${name}`}
              onClick={() => removePlayers([id], `Removed ${name}.`)}
            >
              Remove
            </button>
          </div>
        );
      })}
    </div>
  );
}

function Categories({ roster, meta, mode }: { roster: number[]; meta: Meta; mode: Mode }) {
  const analysis = useTeamAnalysis(roster);
  if (!analysis.data) {
    return <p role={analysis.error ? "alert" : undefined}>{analysis.error?.message ?? "Loading"}</p>;
  }
  return (
    <>
      {analysis.error && (
        <p className="notice" role="alert">
          These may be out of date. {analysis.error.message}
        </p>
      )}
      <CategoryBars analysis={analysis.data} meta={meta} mode={mode} />
      <ul className={styles.notesList}>
        {analysis.data.feedback.map((note) => (
          <li key={note}>{note}</li>
        ))}
      </ul>
    </>
  );
}

/** Strongest first. Zero is the average player projected for 500+ minutes. */
function CategoryBars({ analysis, meta, mode }: { analysis: TeamAnalysis; meta: Meta; mode: Mode }) {
  const rows = [...analysis.categories].sort((a, b) => b.score - a.score);
  const widest = Math.max(1, ...rows.map((c) => Math.abs(c.score)));
  return (
    <table className={styles.bars}>
      <thead>
        <tr>
          <th scope="col">Category</th>
          <th scope="col">{mode === "totals" ? "Season total" : "Per game"}</th>
          <th scope="col" className={styles.barCell}>
            <span className="visually-hidden">Strength</span>
          </th>
          <th scope="col" title="Average of your players' category scores">
            Score
          </th>
        </tr>
      </thead>
      <tbody>
        {rows.map((c) => {
          const percent = meta.categories.find((m) => m.key === c.key)!.is_percent;
          return (
            <tr key={c.key}>
              <th scope="row">{c.label}</th>
              <td>{formatCategory(mode === "totals" ? c.total : c.per_game, percent, mode)}</td>
              <td className={styles.barCell}>
                <Bar share={c.score / widest} />
              </td>
              <td>{`${c.score > 0 ? "+" : ""}${c.score.toFixed(2)}`}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}
