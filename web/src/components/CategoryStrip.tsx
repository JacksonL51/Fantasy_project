import type { Meta, Player } from "../api/client";
import styles from "./CategoryStrip.module.css";
import { strength, strengthText } from "./strength";

/** Nine small colored cells, one per category: a player's shape at a glance. */
export function CategoryStrip({ scores, meta }: { scores: Player["scores"]; meta: Meta }) {
  const text = strengthText(scores, meta.categories, meta);
  return (
    <span className={styles.strip} role="img" aria-label={text} title={text}>
      {meta.categories.map((category) => {
        const kind = strength(scores[category.key], meta);
        return <i key={category.key} className={kind ? styles[kind] : undefined} />;
      })}
    </span>
  );
}
