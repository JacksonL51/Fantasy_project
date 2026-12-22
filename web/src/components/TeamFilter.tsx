import { useEffect, useRef, useState } from "react";
import styles from "./TeamFilter.module.css";

type Props = { teams: string[]; chosen: string[]; onChange: (teams: string[]) => void };

/** Picks any number of NBA teams. None chosen means all of them. */
export function TeamFilter({ teams, chosen, onChange }: Props) {
  const [open, setOpen] = useState(false);
  const area = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    const outside = (event: Event) => {
      if (!area.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
    };
  }, [open]);

  const text =
    chosen.length === 0 ? "All teams" : chosen.length < 4 ? chosen.join(", ") : `${chosen.length} teams`;
  // A team from an old link stays listed, so it can be cleared.
  const options = [...new Set([...teams, ...chosen])].sort();
  return (
    <div
      ref={area}
      className={styles.area}
      onKeyDown={(event) => {
        if (event.key === "Escape" && open) {
          setOpen(false);
          button.current?.focus();
        }
      }}
    >
      <button
        ref={button}
        type="button"
        className={`field ${styles.open}`}
        aria-expanded={open}
        aria-label={`Team filter: ${text}`}
        onClick={() => setOpen(!open)}
      >
        {text}
      </button>
      {open && (
        <div className={styles.menu} role="group" aria-label="Teams">
          <div className={styles.grid}>
            {options.map((team) => (
              <label key={team}>
                <input
                  type="checkbox"
                  checked={chosen.includes(team)}
                  onChange={(event) =>
                    onChange(
                      event.target.checked
                        ? [...chosen, team].sort()
                        : chosen.filter((t) => t !== team),
                    )
                  }
                />
                {team}
              </label>
            ))}
          </div>
          <button
            type="button"
            className="button small"
            disabled={chosen.length === 0}
            onClick={() => onChange([])}
          >
            Show all teams
          </button>
        </div>
      )}
    </div>
  );
}
