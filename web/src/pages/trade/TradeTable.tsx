import type { AverageLine, Meta, Player, TradeAnalysis } from "../../api/client";
import { strength } from "../../components/strength";
import tableStyles from "../../players/PlayerTable.module.css";
import { PlayerRow, usePhone } from "../../players/PlayerTable";
import { formatCategory, type Mode } from "../../players/table";
import styles from "./TradeTable.module.css";

type Props = {
  trade: TradeAnalysis;
  giving: Player[];
  getting: Player[];
  meta: Meta;
  mode: Mode;
};

/**
 * The players in the trade. Per game adds each side of 2+ as one average player; season
 * totals adds the team before, after and the change.
 */
export function TradeTable({ trade, giving, getting, meta, mode }: Props) {
  const phone = usePhone();
  const side = (title: string, players: Player[], average: AverageLine | null) =>
    players.length > 0 && (
      <tbody>
        <Section title={title} />
        {players.map((player) => (
          <PlayerRow key={player.id} player={player} meta={meta} mode={mode} colors phone={phone} />
        ))}
        {mode === "per_game" && average && (
          <TeamRow
            label="Average"
            meta={meta}
            line={average}
            cell={(key, percent) => formatCategory(average.per_game[key], percent, "per_game")}
            tint={(key) => average.scores[key]}
          />
        )}
      </tbody>
    );
  const categories = new Map(trade.categories.map((c) => [c.key, c]));

  return (
    <table className={tableStyles.table}>
      <caption className="visually-hidden">Players in the trade</caption>
      <thead>
        <tr>
          <Head label="#" className={tableStyles.rank} title="Overall fantasy rank" />
          <Head label="Player" className={tableStyles.name} />
          <Head label="Value" className={tableStyles.value} title="Fantasy value across all 9 categories" />
          <Head label="GP" className={tableStyles.playing} title="Projected games played" />
          <Head label="MPG" className={tableStyles.playing} title="Projected minutes per game played" />
          {meta.categories.map((c) => (
            <Head key={c.key} label={c.short_label} className={tableStyles.stat} title={c.title} />
          ))}
        </tr>
      </thead>
      {side("You give", giving, trade.giving_average)}
      {side("You get", getting, trade.getting_average)}
      {mode === "totals" && (
        <tbody>
          <Section title="Your team" />
          {(["before", "after"] as const).map((when) => (
            <TeamRow
              key={when}
              label={when === "before" ? "Before" : "After"}
              meta={meta}
              cell={(key, percent) => formatCategory(categories.get(key)![when], percent, "totals")}
            />
          ))}
          <TeamRow
            label="Change"
            meta={meta}
            cell={(key, percent) => {
              const { before, after } = categories.get(key)!;
              return `${after > before ? "+" : ""}${formatCategory(after - before, percent, "totals")}`;
            }}
            // Changes to a whole team are smaller than player scores, so tint them sooner.
            tint={(key) => categories.get(key)!.move * 4}
          />
        </tbody>
      )}
    </table>
  );
}

const Head = ({ label, className, title }: { label: string; className: string; title?: string }) => (
  <th scope="col" className={className}>
    <span className={tableStyles.plainHead} title={title}>
      {label}
    </span>
  </th>
);

const Section = ({ title }: { title: string }) => (
  <tr className={styles.section}>
    <th colSpan={14} scope="rowgroup">
      {title}
    </th>
  </tr>
);

type Key = Meta["categories"][number]["key"];
type TeamRowProps = {
  label: string;
  meta: Meta;
  line?: AverageLine;
  cell: (key: Key, isPercent: boolean) => string;
  tint?: (key: Key) => number;
};

function TeamRow({ label, meta, line, cell, tint }: TeamRowProps) {
  return (
    <tr className={`${styles.team} ${tableStyles.open}`}>
      <td className={tableStyles.rank} />
      <th scope="row" className={tableStyles.name}>
        {label}
      </th>
      <td className={tableStyles.value}>{line?.value.toFixed(1)}</td>
      <td className={line ? tableStyles.playing : `${tableStyles.playing} ${styles.blank}`}>
        <span className={tableStyles.label}>GP</span>
        {line && Math.round(line.gp)}
      </td>
      <td className={line ? tableStyles.playing : `${tableStyles.playing} ${styles.blank}`}>
        <span className={tableStyles.label}>MPG</span>
        {line?.mpg.toFixed(1)}
      </td>
      {meta.categories.map((c) => {
        const kind = tint ? strength(tint(c.key), meta) : null;
        return (
          <td key={c.key} className={kind ? `${tableStyles.stat} ${tableStyles[kind]}` : tableStyles.stat}>
            <span className={tableStyles.label}>{c.short_label}</span>
            {cell(c.key, c.is_percent)}
          </td>
        );
      })}
    </tr>
  );
}
