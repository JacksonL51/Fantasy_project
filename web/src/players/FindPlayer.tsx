import { useEffect, useId, useState } from "react";
import { usePlayers } from "../api/client";
import { Dialog } from "../components/Dialog";
import styles from "./FindPlayer.module.css";
import { filterPlayers } from "./table";

const SHOWN = 8;

/** The header's player search. Opens with / from any page. */
export function FindPlayer({ onPick }: { onPick: (id: number) => void }) {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      const busy = (event.target as HTMLElement).closest?.("input, select, textarea, dialog");
      if (event.key !== "/" || busy || event.ctrlKey || event.metaKey || event.altKey) return;
      event.preventDefault();
      setOpen(true);
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);
  return (
    <>
      <button type="button" className={`button ${styles.open}`} onClick={() => setOpen(true)}>
        Find player <kbd>/</kbd>
      </button>
      {open && (
        <Dialog label="Find a player" className={styles.dialog} onClose={() => setOpen(false)}>
          <Search
            onPick={(id) => {
              setOpen(false);
              onPick(id);
            }}
          />
        </Dialog>
      )}
    </>
  );
}

function Search({ onPick }: { onPick: (id: number) => void }) {
  const [text, setText] = useState("");
  const [current, setCurrent] = useState(0);
  const listId = useId();
  const list = usePlayers("current");
  const found = filterPlayers(list.data?.players ?? [], text, []).slice(0, SHOWN);
  return (
    <>
      <input
        autoFocus
        className={`field ${styles.input}`}
        role="combobox"
        aria-label="Player name"
        aria-expanded={found.length > 0}
        aria-controls={listId}
        aria-activedescendant={found[current] ? `${listId}-${found[current].id}` : undefined}
        placeholder="Player name"
        autoComplete="off"
        value={text}
        onChange={(event) => {
          setText(event.target.value);
          setCurrent(0);
        }}
        onKeyDown={(event) => {
          const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];
          if (step && found.length) {
            event.preventDefault();
            setCurrent((current + step + found.length) % found.length);
          } else if (event.key === "Enter" && found[current]) {
            event.preventDefault();
            onPick(found[current].id);
          }
        }}
      />
      <ul id={listId} role="listbox" aria-label="Players" className={styles.list}>
        {found.map((player, index) => (
          <li
            key={player.id}
            id={`${listId}-${player.id}`}
            role="option"
            aria-selected={index === current}
            onMouseMove={() => setCurrent(index)}
            onClick={() => onPick(player.id)}
          >
            <span className={styles.rank}>{player.rank}</span>
            <b>{player.name}</b>
            <span className="muted">{player.team}</span>
          </li>
        ))}
      </ul>
      {list.error && !list.data && <p role="alert">{list.error.message}</p>}
      {list.data && found.length === 0 && (
        <p className="muted" role="status">
          No projected player matches. Players out for the season aren't listed.
        </p>
      )}
    </>
  );
}
