import { DRAFT, useTeams } from "./teams";

/** Picks the team in use. Hidden options appear only when there's something to pick. */
export function TeamSelect({ onChange }: { onChange?: () => void }) {
  const { league, team, draft, select } = useTeams();
  return (
    <select
      className="field"
      aria-label="Team"
      value={team?.id ?? DRAFT}
      onChange={(event) => {
        const choice = event.target.value;
        select(choice === DRAFT ? DRAFT : Number(choice));
        onChange?.();
      }}
    >
      {league?.teams.map((t) => (
        <option key={t.id} value={t.id}>
          {t.name}
        </option>
      ))}
      {draft && <option value={DRAFT}>{draft.name.trim() || "New team"} (not saved)</option>}
    </select>
  );
}
