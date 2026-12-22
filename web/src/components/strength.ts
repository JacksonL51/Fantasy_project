import type { Category, Meta, Player } from "../api/client";

export type Strength = "goodStrong" | "goodLight" | "badLight" | "badStrong" | null;
export type Bands = Pick<Meta, "tint_light_from" | "tint_strong_from">;

/** Which tint a category score gets. Scores already count fewer turnovers as better. */
export function strength(score: number, bands: Bands): Strength {
  if (score >= bands.tint_strong_from) return "goodStrong";
  if (score >= bands.tint_light_from) return "goodLight";
  if (score <= -bands.tint_strong_from) return "badStrong";
  if (score <= -bands.tint_light_from) return "badLight";
  return null;
}

/** The colors in words: "Strong: PTS, REB. Weak: TOV." */
export function strengthText(
  scores: Player["scores"],
  categories: { key: Category; label: string }[],
  bands: Bands,
): string {
  const labels = (kind: "good" | "bad") =>
    categories
      .filter((c) => strength(scores[c.key], bands)?.startsWith(kind))
      .map((c) => c.label)
      .join(", ") || "none";
  return `Strong: ${labels("good")}. Weak: ${labels("bad")}.`;
}
