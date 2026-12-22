import { useMeta, usePlayerDetail, usePlayers, type Meta, type PlayerDetail } from "../api/client";
import { Bar } from "../components/Bar";
import { CategoryStrip } from "../components/CategoryStrip";
import { Dialog } from "../components/Dialog";
import styles from "./PlayerPanel.module.css";
import { formatCategory } from "./table";

/** One player's details, over whichever page is open. `?player=ID` in the address opens it. */
export function PlayerPanel({ id, onClose }: { id: number; onClose: () => void }) {
  const meta = useMeta();
  const detail = usePlayerDetail(id);
  const error = detail.error ?? meta.error;
  return (
    <Dialog label="Player details" className={styles.panel} onClose={onClose}>
      <button type="button" className={`button small ${styles.close}`} onClick={onClose}>
        Close
      </button>
      {detail.data && meta.data ? (
        <Details detail={detail.data} meta={meta.data} />
      ) : error ? (
        <p role="alert">{error.message}</p>
      ) : (
        <p>Loading</p>
      )}
    </Dialog>
  );
}

const one = (value: number | null | undefined) => (value == null ? "–" : value.toFixed(1));
const whole = (value: number | null | undefined) =>
  value == null ? "–" : Math.round(value).toLocaleString("en-US");

function Details({ detail, meta }: { detail: PlayerDetail; meta: Meta }) {
  const { player, preseason, rookie } = detail;
  const hasPreseason = meta.views.includes("preseason");
  const before = usePlayers("preseason", hasPreseason).data;
  const earlier =
    before?.view === "preseason" ? before.players.find((p) => p.id === player.id) : undefined;
  const playedMpg =
    detail.played_gp && detail.played_minutes != null
      ? detail.played_minutes / detail.played_gp
      : null;
  const weight = detail.minutes_this_season_weight;

  return (
    <>
      <h2>
        {player.name} <span className="muted">{player.team}</span>
      </h2>
      {player.note && <p className={styles.note}>{player.note}</p>}
      <div className={styles.top}>
        <div>
          <strong>#{player.rank}</strong> rank
        </div>
        <div>
          <strong>{player.value.toFixed(1)}</strong> value
        </div>
        <CategoryStrip scores={player.scores} meta={meta} />
      </div>

      <h3>Games and minutes</h3>
      <table className={styles.table}>
        <thead>
          <tr>
            <td />
            <th scope="col">Games</th>
            <th scope="col">Minutes per game</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Played so far</th>
            <td>{whole(detail.played_gp)}</td>
            <td>{one(playedMpg)}</td>
          </tr>
          <tr>
            <th scope="row">Rest of season</th>
            <td>{whole(detail.remaining_gp)}</td>
            <td>{one(detail.remaining_mpg)}</td>
          </tr>
          <tr className={styles.total}>
            <th scope="row">Full season</th>
            <td>{whole(player.gp)}</td>
            <td>{one(player.mpg)}</td>
          </tr>
        </tbody>
      </table>
      {weight != null && weight > 0 && (
        <p className="muted">
          This season's minutes count for {Math.round(weight * 100)}% of the rest-of-season minutes.
          The preseason projection is the other {100 - Math.round(weight * 100)}%.
        </p>
      )}

      {preseason && (
        <>
          <h3>Since preseason</h3>
          <table className={styles.table}>
            <thead>
              <tr>
                <td />
                <th scope="col">Rank</th>
                <th scope="col">Value</th>
                <th scope="col">Games</th>
                <th scope="col">Minutes</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">Preseason</th>
                <td>{preseason.rank}</td>
                <td>{one(preseason.value)}</td>
                <td>{whole(preseason.gp)}</td>
                <td>{one(preseason.mpg)}</td>
              </tr>
              <tr className={styles.total}>
                <th scope="row">Current</th>
                <td>{player.rank}</td>
                <td>{one(player.value)}</td>
                <td>{whole(player.gp)}</td>
                <td>{one(player.mpg)}</td>
              </tr>
            </tbody>
          </table>
        </>
      )}

      <h3>Categories per game</h3>
      <table className={styles.table}>
        <thead>
          <tr>
            <td />
            {earlier && <th scope="col">Preseason</th>}
            <th scope="col">Current</th>
            <th scope="col" className={styles.barCell}>
              <span className="visually-hidden">Strength</span>
            </th>
            <th scope="col">Score</th>
          </tr>
        </thead>
        <tbody>
          {meta.categories.map((c) => {
            const score = player.scores[c.key];
            return (
              <tr key={c.key}>
                <th scope="row">{c.label}</th>
                {earlier && (
                  <td className="muted">
                    {formatCategory(earlier.per_game[c.key], c.is_percent, "per_game")}
                  </td>
                )}
                <td>{formatCategory(player.per_game[c.key], c.is_percent, "per_game")}</td>
                <td className={styles.barCell}>
                  <Bar share={score / 3} />
                </td>
                <td>{signed(score)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="muted">
        A score of 0 is the average player projected for 500+ minutes. Above 0 is better, including
        for turnovers.
      </p>

      {player.is_rookie && (
        <>
          <h3>Draft and college</h3>
          <dl className={styles.facts}>
            <Fact name="Pick" value={player.draft_pick ?? "Undrafted"} />
            <Fact name="Age" value={rookie?.age} />
            <Fact name="Position" value={rookie?.position} />
            <Fact name="Height" value={rookie?.height} />
            <Fact name="College" value={rookie?.college ?? "No college data"} />
            {rookie?.college && (
              <>
                <Fact name="Final season" value={collegeSeason(rookie.college_year)} />
                <Fact
                  name="Per game"
                  value={`${one(rookie.college_pts)} points, ${one(rookie.college_reb)} rebounds, ${one(rookie.college_ast)} assists`}
                />
              </>
            )}
          </dl>
        </>
      )}
    </>
  );
}

const signed = (value: number) => `${value > 0 ? "+" : ""}${value.toFixed(1)}`;

export const collegeSeason = (endYear: number | null) =>
  endYear == null ? null : `${endYear - 1}-${String(endYear % 100).padStart(2, "0")}`;

function Fact({ name, value }: { name: string; value: string | number | null | undefined }) {
  if (value == null) return null;
  return (
    <div>
      <dt>{name}</dt>
      <dd>{value}</dd>
    </div>
  );
}
