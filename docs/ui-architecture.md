# UI move: architecture plan

Status: every page is built (Dec 21, 2026). Still to do: retire Streamlit (step 7) and compare
players (step 8). Design plan: [ui-design.md](ui-design.md).

## Decisions

- **Local only for now** (Dec 21, 2026). No logins, database or hosting.
- **Desktop first; phone is secondary.** Pages must work at phone width, but no phone-only features.

## Recommendation

**React + TypeScript (built with Vite) in the browser, FastAPI on top of the existing Python.**
FastAPI also serves the built frontend, so using the app still means one command and one address.

- The math stays in Python. `rankings.py`, `team_analysis.py` and `league_store.py` already have
  no Streamlit in them, so the API can call them as they are. Nothing gets rewritten in
  TypeScript, so the app and the pipeline can't disagree.
- The parts that fight Streamlit today are the parts React is good at: the sortable table, the
  player picker and the trade builder. `app_shared.py` and `rankings_page.py` already carry
  handwritten HTML, CSS and JavaScript to get around it.

### Alternatives

| Option | Why not |
|---|---|
| Next.js | Its main benefit is a JavaScript server. Python is already the server, so it would be a second one to run. |
| Svelte or Vue | Both would work. React has more ready-made table and accessibility libraries. Choose one of these only if you already prefer it. |
| FastAPI + HTML templates + HTMX | Least new tooling and fine for Rankings. Weaker for a trade builder that updates as you click. |
| Dash, NiceGUI, Reflex | Stay in Python, but have the same design limits you're leaving. |
| Desktop app (Tauri, Electron) | Can wrap this same frontend later if you want an icon to click. |

The cost: a second language, a Node install for development (you have 22.19) and a build step.

## Shape

```
pipeline (unchanged)                 app
ingest -> prep -> model -> project   browser: React
              |                         |  JSON over /api
              v                         v
   data/processed/*.csv  ------>  FastAPI (src/api)
                                     |- player_data.py   load, rank, notes   (new, extracted)
                                     |- rankings.py      value               (unchanged)
                                     |- team_analysis.py feedback, trades    (unchanged)
                                     |- league_store.py  saved teams         (unchanged)
                                            |
                                            v
                                  data/league/teams.json
```

```
src/
  player_data.py        loading, ranks, injury/rookie notes, as-of date (moved out of app_shared.py)
  api/
    main.py             app setup, serves web/dist
    schemas.py          response shapes (Pydantic)
    routes/             players.py, teams.py, analysis.py
web/
  src/
    api/                generated types and fetch hooks
    components/         small shared parts: Bar, CategoryStrip, Dialog, TeamFilter, Toast, ...
    players/            Rankings and Rookies (PlayersPage), stat tables, picker, player details
    teams/              saved and unsaved teams, shared by My Team and Trade
    pages/              myteam, trade
    styles/tokens.css   colors, type, spacing
tests/test_api.py
```

## API

| Endpoint | Purpose |
|---|---|
| `GET /api/meta` | Categories and labels, roster and league limits, tint thresholds, as-of date, last updated |
| `GET /api/players?view=current\|preseason` | Every ranked player: stats, category scores, notes, rookie flag |
| `GET /api/players/{id}` | One player's detail: played so far, rest of season, preseason, injury |
| `GET /api/rookies/details` | Pick, age, height, position, final college season |
| `GET /api/out-for-season` | Players dropped from the projections, so My Team can name them |
| `GET, POST /api/teams` · `PATCH, DELETE /api/teams/{id}` · `PUT /api/teams/active` | Saved teams |
| `POST /api/analysis/team` | Roster in; categories and feedback out |
| `POST /api/analysis/trade` | Roster, giving, getting, league size in; full trade report out |

Decisions behind it:

- **Send every player once; search, sort and filter in the browser.** All 520 players with all
  74 columns are 721 KB, or 99 KB compressed. The API will send fewer columns than that. Typing
  then never waits on the server.
- **Analysis takes a roster, not a team ID,** so it works for unsaved teams too. A sample trade
  took about 35 ms to compute, so the verdict can update on every click.
- **Rank from the projections file, as the app does now.** Don't read `player_rankings.csv`: your
  copy is from Nov 11 while the projections are from Dec 21, because `rankings.py` is a separate step.
- **TypeScript types are generated from the API's schema,** so a renamed field fails the build
  instead of showing a blank cell.
- Blank values become `null`. FG% and FT% stay on the 0-100 scale the CSVs use.

## Frontend libraries

| Need | Choice |
|---|---|
| Pages and URLs | React Router. View, filters and sort live in the URL, so refresh and Back work |
| Server data | TanStack Query |
| Tables | Plain React with small tested sort and filter functions. A table library wasn't needed; sorting 520 rows takes about 0.15 s |
| Menus, dialogs, search lists | The browser's own controls and dialogs, plus two small custom lists. No library was needed |
| Styling | CSS Modules plus design tokens. No component theme, so it won't look like a template |
| Tests | Vitest for logic. Playwright (`npm run test:e2e`) for the main flows, with its own server, made-up players and temporary teams |

## Data safety

- **Your teams are live data.** Development and tests must use a separate folder, set by an
  environment variable such as `FANTASY_LEAGUE_DIR`. Only the real run points at `data/league/`.
- **Two apps, one file.** Saving rewrites all of `teams.json`, so edits in Streamlit and the new
  app at the same time could overwrite each other. The API locks its own saves. Until Streamlit is
  removed, edit teams in only one app at a time.
- **Half-written projections.** `project.py` writes to a temporary file and swaps it in, so the API
  never reads half a file. The API also keeps its last good copy if a read fails.
- **Local only.** The server listens on `127.0.0.1` with no login, so a phone can't reach it yet.
  Opening it to your home Wi-Fi later is a small setting, but anyone on that network could then
  edit your teams.

## If you want it online later

The frontend and API stay the same. What gets added: logins, a database behind `league_store`,
hosting, and a scheduled pipeline run. Check Torvik's and ESPN's terms before that, since
the projections use both.

## Steps

Each step is its own reviewable change, and Streamlit keeps working until the last one.

1. **Extract. Done.** Move the non-Streamlit code from `app_shared.py` into `player_data.py`; Streamlit
   imports it from there. *Done when:* every page shows what it did before.
2. **API. Done.** The endpoints above, with tests. *Done when:* its ranks, team feedback and trade
   verdicts exactly match direct calls to the Python functions.
3. **Rankings page. Done.** App shell, design tokens, the table. *Decision point:* use it for a few
   days. If it isn't clearly better than Streamlit, stop here having spent the least.
4. **My Team. Done.** The first page that saves, tested against a copy of your teams.
5. **Trade Analyzer. Done.**
6. **Rookies. Done.** Mostly the Rankings table with extra columns.
7. **Retire Streamlit.** Delete `dashboard.py`, `app_shared.py` and `app_pages/`; update
   `requirements.txt`, the README and `CLAUDE.md`.
8. **New features.** Player details (done, as a panel over any page), then compare players.

## Running it

- Using it: `python src/serve.py`. Open `http://localhost:8600`. It serves the API and the frontend
  built into `web/dist` (`npm install`, then `npm run build`, in `web/`).
- Trying changes safely: `python src/serve.py --dev` uses a copy of your teams in
  `data/league_dev/`, on port 8601 so it never mixes with the real app.
- API reference: `http://localhost:8600/docs` while it runs.
- Developing: `python src/serve.py --dev`, and `npm run dev` in `web/`, which updates as you edit at
  `http://localhost:5173` and passes `/api` calls through. Both are in `.claude/launch.json`.
- After changing the API's shapes: `python src/serve.py --write-schema`, then `npm run types` in
  `web/`. A test fails if this is forgotten.

FastAPI 0.168.4 is installed and works with the Starlette that Streamlit uses (1.10.0).
