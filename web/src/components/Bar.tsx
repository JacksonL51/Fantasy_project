import styles from "./Bar.module.css";

/** A bar running right of the middle for good and left for bad. `share` is -1 to 1. */
export function Bar({ share }: { share: number }) {
  const width = `${Math.min(Math.abs(share), 1) * 50}%`;
  return (
    <span className={styles.track} aria-hidden="true">
      <i className={share >= 0 ? styles.good : styles.bad} style={{ width }} />
    </span>
  );
}
