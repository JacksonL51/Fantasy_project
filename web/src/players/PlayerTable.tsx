import { memo, useState, useSyncExternalStore } from "react";
import type { Meta, Player } from "../api/client";
import { CategoryStrip } from "../components/CategoryStrip";
import { strength } from "../components/strength";
import styles from "./PlayerTable.module.css";
import { formatCategory, type Mode, type Sort, type SortKey } from "./table";

type Props = {
  players: Player[];
  meta: Meta;
  mode: Mode;
  colors: boolean;
  caption: string;
  mine?: Set<number>; // marked as on `myTeam`
  myTeam?: string;
  sort?: Sort; // without onSort the headers are plain text
  onSort?: (key: SortKey) => void;
  onRemove?: (player: Player) => void; // adds a Remove button to each row
};

const LEADING: { key: SortKey; label: string; title: string; className?: string }[] = [
  { key: "rank", label: "#", title: "Overall fantasy rank. It stays the same however you sort.", className: styles.rank },
  { key: "name", label: "Player", title: "Player name", className: styles.name },
  { key: "value", label: "Value", title: "Fantasy value across all 9 categories", className: styles.value },
  { key: "gp", label: "GP", title: "Projected games played", className: styles.playing },
  { key: "mpg", label: "MPG", title: "Projected minutes per game played", className: styles.playing },
];

const PHONE = window.matchMedia("(max-width: 760px)"); // the same width as in the CSS
export const usePhone = () =>
  useSyncExternalStore(
    (changed) => {
      PHONE.addEventListener("change", changed);
      return () => PHONE.removeEventListener("change", changed);
    },
    () => PHONE.matches,
  );

const NOBODY = new Set<number>();

export function PlayerTable(props: Props) {
  const { players, meta, mode, colors, caption, mine = NOBODY, myTeam = "" } = props;
  const { sort, onSort, onRemove } = props;
  const phone = usePhone();
  const columns = [
    ...LEADING,
    ...meta.categories.map((c) => ({ key: c.key as SortKey, label: c.short_label, title: c.title, className: styles.stat })),
  ];
  return (
    <table className={onSort ? `${styles.table} ${styles.sticky}` : styles.table}>
      <caption className="visually-hidden">{caption}</caption>
      <thead>
        <tr>
          {columns.map((column) => {
            const sorted = column.key === sort?.key;
            return (
              <th
                key={column.key}
                scope="col"
                className={column.className}
                aria-sort={sorted ? (sort?.descending ? "descending" : "ascending") : undefined}
              >
                {onSort ? (
                  <button type="button" title={column.title} onClick={() => onSort(column.key)}>
                    {column.label}
                  </button>
                ) : (
                  <span className={styles.plainHead} title={column.title}>
                    {column.label}
                  </span>
                )}
              </th>
            );
          })}
          {onRemove && (
            <th scope="col" className={styles.action}>
              <span className="visually-hidden">Remove</span>
            </th>
          )}
        </tr>
      </thead>
      <tbody>
        {players.map((player) => (
          <PlayerRow
            key={player.id}
            player={player}
            meta={meta}
            mode={mode}
            colors={colors}
            phone={phone}
            myTeam={mine.has(player.id) ? myTeam : ""}
            onRemove={onRemove}
          />
        ))}
      </tbody>
    </table>
  );
}

type RowProps = {
  player: Player;
  meta: Meta;
  mode: Mode;
  colors: boolean;
  phone: boolean;
  myTeam?: string;
  onRemove?: (player: Player) => void;
};

/** Memoized, so typing in the search box doesn't redraw rows that haven't changed. */
export const PlayerRow = memo(function PlayerRow(props: RowProps) {
  const { player, meta, mode, colors, phone, myTeam, onRemove } = props;
  const [open, setOpen] = useState(false); // phone only: shows the numbers under the strip
  return (
    <tr className={[myTeam && styles.mine, open && styles.open].filter(Boolean).join(" ")}>
      <td className={styles.rank}>{player.rank}</td>
      <th scope="row" className={styles.name}>
        <button
          type="button"
          className={`player-link ${styles.playerName}`}
          data-player={player.id}
          title={myTeam ? `On your team, ${myTeam}` : undefined}
        >
          {player.name}
        </button>
        {myTeam && <span className="visually-hidden"> (on your team)</span>}
        <span className={styles.team}>{player.team}</span>
        {player.note && <span className={styles.note}>{player.note}</span>}
      </th>
      <td className={styles.value}>{player.value.toFixed(1)}</td>
      {phone && (
        <td className={styles.strip}>
          <CategoryStrip scores={player.scores} meta={meta} />
          <span>
            <button type="button" aria-expanded={open} onClick={() => setOpen(!open)}>
              {open ? "Hide stats" : "Show stats"}
              <span className="visually-hidden"> for {player.name}</span>
            </button>
            {onRemove && (
              <button
                type="button"
                aria-label={`Remove ${player.name}`}
                onClick={() => onRemove(player)}
              >
                Remove
              </button>
            )}
          </span>
        </td>
      )}
      <td className={styles.playing}>
        <span className={styles.label}>GP</span>
        {Math.round(player.gp)}
      </td>
      <td className={styles.playing}>
        <span className={styles.label}>MPG</span>
        {player.mpg.toFixed(1)}
      </td>
      {meta.categories.map((category) => {
        const score = player.scores[category.key];
        const kind = colors ? strength(score, meta) : null;
        return (
          <td
            key={category.key}
            className={kind ? `${styles.stat} ${styles[kind]}` : styles.stat}
            title={`${category.label} score ${score > 0 ? "+" : ""}${score.toFixed(1)}`}
          >
            <span className={styles.label}>{category.short_label}</span>
            {formatCategory(player[mode][category.key], category.is_percent, mode)}
          </td>
        );
      })}
      {onRemove && !phone && (
        <td className={styles.action}>
          <button
            type="button"
            className="button small"
            aria-label={`Remove ${player.name}`}
            onClick={() => onRemove(player)}
          >
            Remove
          </button>
        </td>
      )}
    </tr>
  );
});
