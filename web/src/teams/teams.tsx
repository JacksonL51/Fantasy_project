import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { request, type League } from "../api/client";
import { useToast } from "../components/Toast";
import { addToRoster, changeTeam, readDraft, type Draft, type Team, type TeamChanges } from "./roster";

const KEY = ["teams"];
const DRAFT_STORAGE = "fantasy.unsavedTeam";
export const DRAFT = "draft";

type Teams = {
  league: League | undefined;
  error: Error | null;
  retry: () => void;
  /** The team in use on every page: the active saved one, or the unsaved one. */
  team: Team | null;
  draft: Team | null;
  select: (choice: number | typeof DRAFT) => void;
  startDraft: () => void;
  saveDraft: () => Promise<void>;
  discardDraft: () => void;
  /** Change the team in use. Saved teams save right away. */
  update: (change: (team: Team) => TeamChanges) => void;
  /** Rejects with a message if the name can't be used. */
  rename: (name: string) => Promise<void>;
  removePlayers: (ids: number[], text: string) => void;
  deleteTeam: () => void;
};

const TeamsContext = createContext<Teams | null>(null);
export const useTeams = () => useContext(TeamsContext)!;

export function TeamsProvider({ children }: { children: ReactNode }) {
  const client = useQueryClient();
  const toast = useToast();
  const query = useQuery({ queryKey: KEY, queryFn: () => request<League>("/teams") });
  const league = query.data;
  const [draft, setDraft] = useState<Draft | null>(() =>
    readDraft(localStorage.getItem(DRAFT_STORAGE)),
  );
  useEffect(() => {
    if (draft) localStorage.setItem(DRAFT_STORAGE, JSON.stringify(draft));
    else localStorage.removeItem(DRAFT_STORAGE);
  }, [draft]);

  // Saves run one at a time, in order. Only the last answer replaces what's on screen, so
  // quick clicks don't flicker back.
  const { mutateAsync } = useMutation({
    mutationKey: KEY,
    scope: { id: "teams" },
    mutationFn: (save: () => Promise<League>) => save(),
    onSuccess: (answer) => {
      if (client.isMutating({ mutationKey: KEY }) === 1) client.setQueryData(KEY, answer);
    },
    onError: () => client.invalidateQueries({ queryKey: KEY }),
  });

  const value = useMemo<Teams>(() => {
    const active = league?.teams.find((t) => t.id === league.active_id) ?? null;
    const team = draft?.selected ? draft.team : active;

    const save = (send: () => Promise<League>) => mutateAsync(send);
    const saveOrTell = (send: () => Promise<League>) =>
      void save(send).catch((error: Error) => toast({ text: `Not saved. ${error.message}` }));
    const showNow = (change: (league: League) => League) => {
      void client.cancelQueries({ queryKey: KEY });
      client.setQueryData<League>(KEY, (current) => current && change(current));
    };

    function update(change: (team: Team) => TeamChanges) {
      if (draft?.selected) {
        setDraft((d) => d && { ...d, team: { ...d.team, ...change(d.team) } });
        return;
      }
      // Read the newest copy, so two quick clicks both count.
      const latest = client.getQueryData<League>(KEY);
      const current = latest?.teams.find((t) => t.id === latest.active_id);
      if (!current) return;
      const changes = change(current);
      showNow((l) => changeTeam(l, current.id, changes));
      saveOrTell(() => request(`/teams/${current.id}`, "PATCH", changes));
    }

    return {
      league,
      error: query.error,
      retry: () => void query.refetch(),
      team,
      draft: draft?.team ?? null,
      select(choice) {
        if (choice === DRAFT) {
          setDraft((d) => d && { ...d, selected: true });
          return;
        }
        setDraft((d) => d && { ...d, selected: false });
        showNow((l) => ({ ...l, active_id: choice }));
        saveOrTell(() => request("/teams/active", "PUT", { id: choice }));
      },
      startDraft() {
        setDraft((d) => ({
          selected: true,
          team: d?.team ?? { id: null, name: league?.next_name ?? "Team1", league_size: 10, roster: [] },
        }));
      },
      async saveDraft() {
        if (!draft) return;
        const { name, league_size, roster } = draft.team;
        await save(() => request("/teams", "POST", { name, league_size, roster }));
        setDraft(null);
        toast({ text: `Saved ${name.trim()}.` });
      },
      discardDraft() {
        const discarded = draft;
        setDraft(null);
        toast({ text: "Discarded the unsaved team.", undo: () => setDraft(discarded) });
      },
      update,
      async rename(name) {
        if (draft?.selected) {
          setDraft((d) => d && { ...d, team: { ...d.team, name } });
        } else if (active) {
          await save(() => request(`/teams/${active.id}`, "PATCH", { name }));
        }
      },
      removePlayers(ids, text) {
        update((t) => ({ roster: t.roster.filter((id) => !ids.includes(id)) }));
        const from = team?.id ?? null;
        toast({
          text,
          undo: () => {
            if (from === null) {
              setDraft((d) => d && { ...d, team: { ...d.team, roster: addToRoster(d.team.roster, ids) } });
              return;
            }
            // Put them back on the team they left, even if another team is open now.
            const target = client.getQueryData<League>(KEY)?.teams.find((t) => t.id === from);
            if (!target) return;
            const roster = addToRoster(target.roster, ids);
            showNow((l) => changeTeam(l, from, { roster }));
            saveOrTell(() => request(`/teams/${from}`, "PATCH", { roster }));
          },
        });
      },
      deleteTeam() {
        if (!active) return;
        const { name, league_size, roster } = active;
        void save(() => request(`/teams/${active.id}`, "DELETE")).then(
          () =>
            toast({
              text: `Deleted ${name}.`,
              stay: true,
              undo: () => saveOrTell(() => request("/teams", "POST", { name, league_size, roster })),
            }),
          (error: Error) => toast({ text: `Not deleted. ${error.message}` }),
        );
      },
    };
  }, [league, query.error, draft, client, mutateAsync, toast]);

  return <TeamsContext.Provider value={value}>{children}</TeamsContext.Provider>;
}
