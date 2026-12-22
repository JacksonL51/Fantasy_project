import type { MouseEvent } from "react";
import { Link, NavLink, Route, Routes, useLocation } from "react-router";
import { useMeta, usePlayers } from "./api/client";
import styles from "./App.module.css";
import { Message } from "./components/Message";
import { MyTeam } from "./pages/myteam/MyTeam";
import { Trade } from "./pages/trade/Trade";
import { FindPlayer } from "./players/FindPlayer";
import { PlayerPanel } from "./players/PlayerPanel";
import { PlayersPage } from "./players/PlayersPage";
import { idsFromParam, useUrl } from "./url";

const PAGES = [
  { path: "/", label: "Rankings", hasViews: true },
  { path: "/my-team", label: "My Team" },
  { path: "/trade", label: "Trade" },
  { path: "/rookies", label: "Rookies", hasViews: true },
];

export function App() {
  const { pathname } = useLocation();
  const [params, setUrl] = useUrl();
  const asOf = usePlayers("current").data?.as_of;
  const views = useMeta().data?.views ?? [];
  const preseason = params.get("view") === "preseason" && views.includes("preseason");
  const [openPlayer] = idsFromParam(params.get("player"));
  const open = (id: number) => setUrl({ player: String(id) });

  // Every player name on every page is a button with data-player, handled once here.
  function onClick(event: MouseEvent) {
    const name = (event.target as HTMLElement).closest<HTMLElement>("[data-player]");
    if (name) open(Number(name.dataset.player));
  }

  return (
    <>
      <header className={styles.bar}>
        <div className={`page ${styles.inner}`}>
          <nav className={styles.nav} aria-label="Pages">
            {PAGES.map((page) => (
              // Current or Preseason carries over between the two pages that have it.
              <NavLink
                key={page.path}
                to={{ pathname: page.path, search: page.hasViews && preseason ? "?view=preseason" : "" }}
                end
              >
                {page.label}
              </NavLink>
            ))}
          </nav>
          <span className={styles.asOf}>{asOf}</span>
          <FindPlayer onPick={open} />
        </div>
      </header>
      <main onClick={onClick}>
        <Routes>
          <Route path="/" element={<PlayersPage key="rankings" />} />
          <Route path="/rookies" element={<PlayersPage key="rookies" rookies />} />
          <Route path="/my-team" element={<MyTeam />} />
          <Route path="/trade" element={<Trade />} />
          <Route
            path="*"
            element={
              <Message title="There's no page at this address" text={pathname}>
                <Link className="player-link" to="/">
                  Go to Rankings
                </Link>
              </Message>
            }
          />
        </Routes>
      </main>
      {openPlayer !== undefined && (
        <PlayerPanel key={openPlayer} id={openPlayer} onClose={() => setUrl({ player: "" })} />
      )}
    </>
  );
}
