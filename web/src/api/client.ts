import { keepPreviousData, useQuery } from "@tanstack/react-query";
import type { components } from "./schema";

type Schemas = components["schemas"];
export type Player = Schemas["Player"];
export type PlayerList = Schemas["PlayerList"];
export type PlayerDetail = Schemas["PlayerDetail"];
export type RookieDetail = Schemas["RookieDetail"];
export type Meta = Schemas["Meta"];
export type League = Schemas["LeagueOut"];
export type SavedTeam = Schemas["TeamOut"];
export type TeamAnalysis = Schemas["TeamAnalysis"];
export type TradeAnalysis = Schemas["TradeAnalysis"];
export type AverageLine = Schemas["AverageLine"];
export type Category = Schemas["CategoryInfo"]["key"];
export type View = PlayerList["view"];

/** An error whose message is ready to show. */
export class ApiError extends Error {}

export async function request<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError("The app's server isn't running. Start it with python src/serve.py.");
  }
  if (!response.ok) {
    const answer = await response.json().catch(() => null);
    throw new ApiError(
      typeof answer?.detail === "string"
        ? answer.detail
        : "The app's server didn't answer properly. Check the window running python src/serve.py.",
    );
  }
  return response.json();
}

export const useMeta = () =>
  useQuery({ queryKey: ["meta"], queryFn: () => request<Meta>("/meta") });

export const usePlayers = (view: View, enabled = true) =>
  useQuery({
    queryKey: ["players", view],
    queryFn: () => request<PlayerList>(`/players?view=${view}`),
    placeholderData: keepPreviousData,
    enabled,
  });

export const usePlayerDetail = (id: number) =>
  useQuery({
    queryKey: ["player", id],
    queryFn: () => request<PlayerDetail>(`/players/${id}`),
  });

export const useRookieDetails = (enabled: boolean) =>
  useQuery({
    queryKey: ["rookies"],
    queryFn: () => request<RookieDetail[]>("/rookies/details"),
    enabled,
  });

export const useOutForSeason = () =>
  useQuery({
    queryKey: ["out"],
    queryFn: () => request<Schemas["OutPlayer"][]>("/out-for-season"),
  });

export const useTeamAnalysis = (roster: number[]) =>
  useQuery({
    queryKey: ["analysis", "team", roster],
    queryFn: () => request<TeamAnalysis>("/analysis/team", "POST", { roster }),
    placeholderData: keepPreviousData,
    enabled: roster.length > 0,
  });

export type Trade = Schemas["TradeRequest"];
export const useTradeAnalysis = (trade: Trade) =>
  useQuery({
    queryKey: ["analysis", "trade", trade],
    queryFn: () => request<TradeAnalysis>("/analysis/trade", "POST", trade),
    placeholderData: keepPreviousData,
    enabled: (trade.giving?.length ?? 0) + (trade.getting?.length ?? 0) > 0,
  });
