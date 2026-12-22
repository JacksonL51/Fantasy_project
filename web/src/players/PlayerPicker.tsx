import { memo, useDeferredValue, useMemo, useRef, useState } from "react";
import type { Meta, Player } from "../api/client";
import { CategoryStrip } from "../components/CategoryStrip";
import styles from "./PlayerPicker.module.css";
import { filterPlayers } from "./table";

type Props = {
  players: Player[]; // best first
  exclude: number[];
  meta: Meta;
  full: string; // why nobody can be added, or ""
  onAdd: (id: number) => void;
};

/** Search and a scrolling list of players to add, best available first. */
export function PlayerPicker({ players, exclude, meta, full, onAdd }: Props) {
  const [search, setSearch] = useState("");
  const needle = useDeferredValue(search);
  const box = useRef<HTMLInputElement>(null);
  const available = useMemo(() => {
    const taken = new Set(exclude);
    return filterPlayers(players, needle, []).filter((p) => !taken.has(p.id));
  }, [players, exclude, needle]);

  return (
    <div>
      <input
        ref={box}
        className={`field ${styles.search}`}
        type="search"
        placeholder="Search players to add"
        aria-label="Search players to add"
        value={search}
        onChange={(event) => setSearch(event.target.value)}
      />
      <p className={styles.count} role="status">
        {full || `${available.length} available, best first`}
      </p>
      {/* One click handler for the list keeps its rows cheap to redraw. */}
      <ul
        className={styles.list}
        onClick={(event) => {
          const button = (event.target as HTMLElement).closest<HTMLElement>("[data-add]");
          if (!button) return;
          onAdd(Number(button.dataset.add));
          setSearch("");
          // The row is about to go, so keyboard users go back to the search box.
          if (event.detail === 0) box.current?.focus();
        }}
      >
        {available.map((player) => (
          <PickerRow key={player.id} player={player} meta={meta} disabled={Boolean(full)} />
        ))}
      </ul>
      {available.length === 0 && <p className="muted">No available players match this search.</p>}
    </div>
  );
}

const PickerRow = memo(function PickerRow(props: { player: Player; meta: Meta; disabled: boolean }) {
  const { player, meta, disabled } = props;
  return (
    <li className={styles.row}>
      <span className={styles.rank}>{player.rank}</span>
      <span className={styles.who}>
        <button type="button" className="player-link" data-player={player.id}>
          {player.name}
        </button>{" "}
        <span className="muted">{player.team}</span>
      </span>
      <CategoryStrip scores={player.scores} meta={meta} />
      <button
        type="button"
        className="button small"
        data-add={player.id}
        disabled={disabled}
        aria-label={`Add ${player.name}`}
      >
        Add
      </button>
    </li>
  );
});
