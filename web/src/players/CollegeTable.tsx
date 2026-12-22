import type { Player, RookieDetail } from "../api/client";
import styles from "./CollegeTable.module.css";
import { collegeSeason } from "./PlayerPanel";
import { plainText } from "./table";

type Row = { player: Player; detail: RookieDetail | undefined };
type Column = {
  key: string;
  label: string;
  title?: string;
  text?: boolean; // left-aligned, and sorts A to Z first
  low?: boolean; // low numbers first, such as picks
  sort: (row: Row) => string | number | null | undefined;
  show?: (row: Row) => string | number | null | undefined;
};

const college = (key: string, label: string, title: string, field: keyof RookieDetail): Column => ({
  key,
  label,
  title,
  sort: ({ detail }) => detail?.[field],
  show: ({ detail }) => (detail?.[field] as number | null | undefined)?.toFixed(1),
});
/** Heights such as 6'10" in inches, so they sort by size and not as text. */
export const inches = (height: string | null | undefined) => {
  const parts = height?.match(/^(\d+)'(\d+)"$/);
  return parts ? Number(parts[1]) * 12 + Number(parts[2]) : null;
};

const COLUMNS: Column[] = [
  { key: "rank", label: "#", title: "Overall fantasy rank", low: true, sort: (r) => r.player.rank },
  { key: "name", label: "Player", text: true, sort: (r) => plainText(r.player.name) },
  { key: "pick", label: "Pick", title: "Draft pick", low: true, sort: (r) => r.player.draft_pick },
  { key: "age", label: "Age", low: true, sort: (r) => r.detail?.age, show: (r) => r.detail?.age?.toFixed(0) },
  { key: "pos", label: "Pos", title: "The NBA's listed position", text: true, sort: (r) => r.detail?.position },
  { key: "height", label: "Height", sort: (r) => inches(r.detail?.height), show: (r) => r.detail?.height },
  { key: "college", label: "College", text: true, sort: (r) => r.detail?.college, show: (r) => r.detail?.college ?? "No college data" },
  { key: "season", label: "Final season", sort: (r) => r.detail?.college_year, show: (r) => collegeSeason(r.detail?.college_year ?? null) },
  { key: "class", label: "Class", text: true, sort: (r) => r.detail?.college_class },
  college("cpts", "PTS", "College points per game", "college_pts"),
  college("creb", "REB", "College rebounds per game", "college_reb"),
  college("cast", "AST", "College assists per game", "college_ast"),
  college("cstl", "STL", "College steals per game", "college_stl"),
  college("cblk", "BLK", "College blocks per game", "college_blk"),
  college("bpm", "BPM", "College box plus-minus", "college_bpm"),
];

type Props = {
  players: Player[];
  details: RookieDetail[];
  sort: string; // a column key, with "-" in front for the reverse of its first-click order
  onSort: (sort: string) => void;
};

/** Rookies' draft details and final college season. */
export function CollegeTable({ players, details, sort, onSort }: Props) {
  const byId = new Map(details.map((d) => [d.id, d]));
  const column = COLUMNS.find((c) => c.key === sort.replace("-", "")) ?? COLUMNS[0];
  const reversed = sort.startsWith("-");
  const lowFirst = Boolean(column.text || column.low) !== reversed;
  const rows = players
    .map((player) => ({ player, detail: byId.get(player.id) }))
    .sort((a, b) => {
      const x = column.sort(a);
      const y = column.sort(b);
      if (x === y || (x == null && y == null)) return a.player.rank - b.player.rank;
      if (x == null) return 1; // blanks last, whichever way it's sorted
      if (y == null) return -1;
      return x < y === lowFirst ? -1 : 1;
    });
  return (
    <div className={styles.scroll}>
      <table className={styles.table}>
        <caption className="visually-hidden">Rookies' draft and college details</caption>
        <thead>
          <tr>
            {COLUMNS.map((c) => (
              <th
                key={c.key}
                scope="col"
                className={c.text ? styles.text : undefined}
                aria-sort={c === column ? (lowFirst ? "ascending" : "descending") : undefined}
              >
                <button
                  type="button"
                  title={c.title}
                  onClick={() => onSort(c === column && !reversed ? `-${c.key}` : c.key)}
                >
                  {c.label}
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.player.id}>
              {COLUMNS.map((c) =>
                c.key === "name" ? (
                  <th key={c.key} scope="row" className={styles.text}>
                    <button type="button" className="player-link" data-player={row.player.id}>
                      {row.player.name}
                    </button>{" "}
                    <span className="muted">{row.player.team}</span>
                  </th>
                ) : (
                  <td key={c.key} className={c.text ? styles.text : undefined}>
                    {(c.show ?? c.sort)(row)}
                  </td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
