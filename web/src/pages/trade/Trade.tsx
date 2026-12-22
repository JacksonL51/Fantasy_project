import { Link } from "react-router";
import {
  useMeta,
  usePlayers,
  useTradeAnalysis,
  type Meta,
  type Player,
  type TradeAnalysis,
} from "../../api/client";
import { Bar } from "../../components/Bar";
import { CategoryStrip } from "../../components/CategoryStrip";
import { Message } from "../../components/Message";
import { Segmented } from "../../components/Segmented";
import { PlayerPicker } from "../../players/PlayerPicker";
import { MODES } from "../../players/PlayersPage";
import { formatCategory, type Mode } from "../../players/table";
import type { Team } from "../../teams/roster";
import { TeamSelect } from "../../teams/TeamSelect";
import { useTeams } from "../../teams/teams";
import { idsFromParam, useUrl } from "../../url";
import styles from "./Trade.module.css";
import { TradeTable } from "./TradeTable";

export function Trade() {
  const teams = useTeams();
  const meta = useMeta();
  const list = usePlayers("current");
  const error = teams.error ?? meta.error ?? list.error;
  const players = list.data?.players;

  if (!teams.league || !meta.data || !players) {
    return error ? (
      <Message title="Trade can't load" text={error.message}>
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
  if (!teams.team) {
    return (
      <Message title="Create a team first" text="Trades are measured against one of your teams.">
        <Link className="player-link" to="/my-team">
          Go to My Team
        </Link>
      </Message>
    );
  }
  return (
    <div className="page">
      <h1 className="visually-hidden">Trade</h1>
      {error && (
        <p className={`notice ${styles.topNotice}`} role="alert">
          These may be out of date. {error.message}
        </p>
      )}
      <TradeBuilder team={teams.team} players={players} meta={meta.data} />
    </div>
  );
}

/** The players on each side are in the address, so a trade can be bookmarked or reopened. */
function TradeBuilder({ team, players, meta }: { team: Team; players: Player[]; meta: Meta }) {
  const [params, setUrl] = useUrl();
  const mode: Mode = params.get("stats") === "totals" ? "totals" : "per_game";
  const byId = new Map(players.map((p) => [p.id, p]));
  const roster = players.filter((p) => team.roster.includes(p.id));
  // Drop anyone the address names who no longer fits: gone from the roster, or since added.
  const giving = idsFromParam(params.get("give")).filter((id) => roster.some((p) => p.id === id));
  const getting = idsFromParam(params.get("get"))
    .filter((id) => byId.has(id) && !team.roster.includes(id))
    .slice(0, meta.roster_size);

  const setGiving = (ids: number[]) => setUrl({ give: ids.join(",") }, true);
  const setGetting = (ids: number[]) => setUrl({ get: ids.join(",") }, true);

  return (
    <>
      <div className={styles.controls}>
        <TeamSelect onChange={() => setUrl({ give: "", get: "" }, true)} />
        <span className="muted">{team.league_size}-team league</span>
        {(giving.length > 0 || getting.length > 0) && (
          <button type="button" className="button" onClick={() => setUrl({ give: "", get: "" })}>
            Start over
          </button>
        )}
      </div>
      {roster.length === 0 ? (
        <Message title={`${team.name} has no players yet`} text="Add some, then come back to try trades.">
          <Link className="player-link" to="/my-team">
            Go to My Team
          </Link>
        </Message>
      ) : (
        <>
          <div className={styles.columns}>
            <section aria-labelledby="give">
              <h2 id="give">You give</h2>
              {roster.map((player) => (
                <label key={player.id} className={styles.pick}>
                  <input
                    type="checkbox"
                    checked={giving.includes(player.id)}
                    onChange={(event) =>
                      setGiving(
                        event.target.checked
                          ? [...giving, player.id]
                          : giving.filter((id) => id !== player.id),
                      )
                    }
                  />
                  <Who player={player} />
                  <CategoryStrip scores={player.scores} meta={meta} />
                  <span className={styles.value}>{player.value.toFixed(1)}</span>
                </label>
              ))}
            </section>
            <section aria-labelledby="get" className={styles.get}>
              <h2 id="get">You get</h2>
              {getting.map((id) => {
                const player = byId.get(id)!;
                return (
                  <div key={id} className={`${styles.pick} ${styles.chosen}`}>
                    <button
                      type="button"
                      className="button small"
                      aria-label={`Remove ${player.name}`}
                      onClick={() => setGetting(getting.filter((other) => other !== id))}
                    >
                      ×
                    </button>
                    <Who player={player} />
                    <CategoryStrip scores={player.scores} meta={meta} />
                    <span className={styles.value}>{player.value.toFixed(1)}</span>
                  </div>
                );
              })}
              <div className={getting.length ? styles.pickerGap : undefined}>
                <PlayerPicker
                  players={players}
                  exclude={[...team.roster, ...getting]}
                  meta={meta}
                  full={getting.length >= meta.roster_size ? "That's as many players as fit on a roster." : ""}
                  onAdd={(id) => setGetting([...getting, id])}
                />
              </div>
            </section>
            <Result
              roster={team.roster}
              giving={giving}
              getting={getting}
              leagueSize={team.league_size}
              meta={meta}
              byId={byId}
              mode={mode}
              onMode={(m) => setUrl({ stats: m === "per_game" ? "" : m }, true)}
            />
          </div>
        </>
      )}
    </>
  );
}

const Who = ({ player }: { player: Player }) => (
  <span className={styles.who}>
    <b>{player.name}</b> <span className="muted">{player.team}</span>
  </span>
);

type ResultProps = {
  roster: number[];
  giving: number[];
  getting: number[];
  leagueSize: number;
  meta: Meta;
  byId: Map<number, Player>;
  mode: Mode;
  onMode: (mode: Mode) => void;
};

function Result(props: ResultProps) {
  const { roster, giving, getting, leagueSize, meta, byId, mode, onMode } = props;
  const analysis = useTradeAnalysis({ roster, giving, getting, league_size: leagueSize });
  if (!giving.length && !getting.length) {
    return (
      <section className={styles.result}>
        <h2 className={styles.verdict}>Pick the players</h2>
        <p className="muted">
          Tick who you'd give and add who you'd get. The result updates as you go.
        </p>
      </section>
    );
  }
  // After an error, an older answer would be for a different trade, so don't show it.
  if (analysis.error || !analysis.data) {
    return (
      <section className={styles.result}>
        <p role={analysis.error ? "alert" : undefined}>{analysis.error?.message ?? "Working it out"}</p>
      </section>
    );
  }
  const trade = analysis.data;
  return (
    <>
      <h2 className={`${styles.verdict} ${styles.phoneVerdict}`}>{trade.verdict}</h2>
      <section className={styles.result} aria-label="Result" aria-busy={analysis.isPlaceholderData}>
        <h2 className={styles.verdict} aria-live="polite">
          {trade.verdict}
        </h2>
        <ResultBody trade={trade} meta={meta} byId={byId} />
      </section>
      <section className={styles.details} aria-labelledby="details">
        <div className={styles.detailsHead}>
          <h2 id="details">Trade details</h2>
          <Segmented label="Stats" options={MODES} value={mode} onChange={onMode} />
        </div>
        <TradeTable
          trade={trade}
          giving={giving.map((id) => byId.get(id)!)}
          getting={getting.map((id) => byId.get(id)!)}
          meta={meta}
          mode={mode}
        />
        <p className="muted">
          {mode === "per_game"
            ? "Average shows a side as one player: the average of their per-game lines."
            : "On the Change row, blue helps your team and red hurts it, including for turnovers."}{" "}
          The verdict always uses season totals, so games played count, and an injured player's
          total is lower.
        </p>
      </section>
    </>
  );
}

const signed = (value: number, digits: number) => `${value > 0 ? "+" : ""}${value.toFixed(digits)}`;

function ResultBody({ trade, meta, byId }: { trade: TradeAnalysis; meta: Meta; byId: Map<number, Player> }) {
  const widest = Math.max(0.3, ...trade.categories.map((c) => Math.abs(c.move)));
  const dropped = trade.dropped.map((id) => byId.get(id)?.name).join(", ");
  return (
    <>
      <div className={styles.summary}>
        <div>
          <strong>{signed(trade.overall_change, 2)}</strong> average category change
        </div>
        <div title="Player value counts games only partly and doesn't add up exactly across players, so it can disagree with the verdict.">
          <strong>
            {trade.value_out.toFixed(1)} to {trade.value_in.toFixed(1)}
          </strong>{" "}
          player value ({signed(trade.value_in - trade.value_out, 1)})
        </div>
      </div>
      <table className={styles.categories}>
        <thead>
          <tr>
            <td />
            <th scope="col">Before</th>
            <th scope="col" className={styles.barCell}>
              <span className="visually-hidden">Effect</span>
            </th>
            <th scope="col">After</th>
            <th scope="col">Change</th>
          </tr>
        </thead>
        <tbody>
          {trade.categories.map((c) => {
            const info = meta.categories.find((m) => m.key === c.key)!;
            const change = c.after - c.before;
            const text = formatCategory(change, info.is_percent, "totals");
            const big = Math.abs(c.move) >= meta.trade_category_move;
            return (
              <tr key={c.key}>
                <th scope="row">{info.short_label}</th>
                <td className="muted">{formatCategory(c.before, info.is_percent, "totals")}</td>
                <td className={styles.barCell}>
                  <Bar share={c.move / widest} />
                </td>
                <td>{formatCategory(c.after, info.is_percent, "totals")}</td>
                <td className={big ? (c.move > 0 ? styles.better : styles.worse) : undefined}>
                  {change > 0 ? `+${text}` : text}
                  {big && (
                    <span className="visually-hidden">{c.move > 0 ? " better" : " worse"}</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <ul className={styles.assumptions}>
        {dropped && <li>Your roster would be over the limit, so this assumes you drop {dropped}.</li>}
        {trade.replacements > 0 && (
          <li>
            {trade.replacements === 1
              ? "This leaves an open spot, so it assumes a replacement-level pickup."
              : `This leaves ${trade.replacements} open spots, so it assumes a replacement-level pickup for each.`}
          </li>
        )}
        <li>Season totals. Bars to the right help you, including fewer turnovers.</li>
      </ul>
    </>
  );
}
