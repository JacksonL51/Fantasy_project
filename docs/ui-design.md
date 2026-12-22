# UI move: design plan

Status: built in the Arena direction, on every page. Compare players is still to do. Based on the
Streamlit app at 1400 px and phone width on Dec 21, 2026.
Architecture plan: [ui-architecture.md](ui-architecture.md).

## What to fix

| Today | Change |
|---|---|
| Rankings: title, switch, date, caption and legend take up nearly half the screen before the first player | One compact toolbar, with players starting right under it |
| The top 10 appears twice, and the full list scrolls inside a box within the page | One table that scrolls with the page, under a fixed header |
| Red means "weak", but the active tab and toggle are also red | An accent color that is neither blue nor red |
| My Team: feedback sits below the add and remove lists, so you can't see what an add did | Team categories stay visible while you add players |
| Trade: the verdict appears below the whole roster | A result panel that is always on screen |
| Phone: only rank, name and team fit; no stats are visible | A phone layout, not a shrunken table |
| Players are just rows; you can't open one | Click a name for the player's detail |
| Explanations sit in a long list at the bottom | Short explanations on the thing they explain |

Keep: blue for strong and red for weak (it avoids red-green), tinting by category score, rank that
stays put when you sort, and accent-free search ("jokic" finds Jokić).

## Principles

1. **The numbers are the interface.** Dense, aligned and quiet. Decoration doesn't compete with them.
2. **Every action shows its effect.** Adding a player or changing a trade updates the result in view.
3. **Color means one thing.** Blue and red are only for category strength.
4. **Say how sure it is.** Mark rookies, injuries and thin data next to the number they affect.

## Navigation

Rankings · My Team · Trade · Rookies, in a slim top bar. On the right: the as-of date and a player
search that opens with `/` from anywhere. On phones, the four pages become a bottom bar.

Current / Preseason sits in the toolbar on Rankings and Rookies only. My Team and Trade
always use current, as now.

## Rankings

```
 Rankings  My Team  Trade  Rookies                    As of Dec 20   [/ Find player ]
 -------------------------------------------------------------------------------------
 [Current|Preseason]  [Per game|Totals]  [All teams v]  [Colors on]        520 players
 -------------------------------------------------------------------------------------
  #  Player                    Value   GP  MPG |  PTS  3PM  REB  AST  STL  BLK  TOV | FG%  FT%
  1  Victor Wembanyama  SAS     21.9   67 31.5 | 30.4  2.2 12.3  3.2  1.3  3.6  2.3 | 52.3 80.3
     Out until Dec 23
  2  Nikola Jokić       DEN     17.4   70 35.9 | 24.6  1.4 10.6  8.9  1.5  0.8  3.7 | 54.1 84.5
```

- Header row and the player column stay fixed while scrolling.
- Team moves beside the name, which frees a column.
- Players on your active team get a small marker, so you can see who is already yours.
- Hover or focus a stat to see its category score.
- Later: a "last 10 games" view and a position filter. Position data is the NBA's coarse G/F/C
  label, not ESPN or Yahoo eligibility, so a filter must say so.

## My Team

```
 JT (ESPN) v    10-team league    [New team] [...]
 --------------------------------------+-----------------------------------------------
  Add players  [ search            ]   |  Categories              per game    score
  #21 Player A   DEN  [strip]   Add    |  PTS   ########|          18.2       +0.71
  #22 Player B   MIA  [strip]   Add    |  BLK       |###            0.4       -0.38
  ...                                  |  Strongest ...  Weakest ...
 --------------------------------------+-----------------------------------------------
  Roster 12 of 13   (full stat table, with Remove on each row)
```

- `[strip]` is nine small colored cells, one per category: a player's shape at a glance. The same
  strip appears in search, trades and on phones.
- Category bars run left or right of zero, sorted strongest first. Zero is the average player
  projected for 500+ minutes, and the label says so. It is not a grade or a comparison with other
  fantasy teams, in keeping with your decision to leave out a team baseline.
- Removing a player or deleting a team shows Undo.
- An unsaved new team survives a page reload.

## Trade

```
  You give                 |  You get                  |  Helps your team    +0.12
  [x] Player A   [strip]   |  Player C  [strip]   x    |  Value 14.2 -> 16.0
  [x] Player B   [strip]   |  + Add player             |  PTS  --|####
  [ ] Player C   [strip]   |                           |  BLK ##|--
                           |                           |  Assumes you drop Player D
 ---------------------------------------------------------------------------------------
  Details: per game | season totals   (same rows as today)
```

- The result panel recalculates on each change and stays in view.
- Assumptions (a forced drop, a replacement pickup) appear beside the verdict because they change it.
- The verdict keeps its words. Color supports them and never replaces them.
- A trade can be shared or reopened from its URL.

## Rookies

The Rankings table, plus a Stats / Draft and college switch instead of a second table below. Keep
the drafted and undrafted filter.

## Player detail (new)

Opens as a side panel over any page and as its own page from a link. It uses data the pipeline
already writes:

- Rank, value, category strip, injury note and return date.
- **Played so far / Rest of season / Full season:** games and minutes, and how much weight this
  season's minutes carry.
- Current against preseason: rank and minutes, which answers "why did he move?"
- For rookies: pick, age, height and college season.
- Later: a game-by-game chart from the saved game logs, and what changed since the last update
  (this needs the pipeline to keep dated copies).

## Phone

Secondary: desktop layouts are decided first, and this is the simple version that keeps the app
usable at phone width.

Each player is one row: rank, name, team, value, and the nine-cell strip underneath. Tap for the
numbers. A sort menu replaces the column headers. My Team and Trade become single columns, with the
result pinned at the bottom.

## Look: Arena

Chosen Dec 21, 2026 from the [mockups](mockups/ui-mockups.html), which are the visual reference.

| Token | Value | Use |
|---|---|---|
| Background | `#1a1c1e` | Page |
| Raised | `#24272a` | Result panel, inputs, selected rows |
| Hover | `#2b2f32` | Row hover |
| Text / muted | `#efece5` / `#aaa69d` | Main / secondary text |
| Line | `#33373a` | Dividers |
| Accent | `#f2b134`, with `#1f1804` text on it | Current page, selected controls, your players |
| Strong | `rgba(80,145,235,.17)` / `.46` | Category score 1+ / 2+ |
| Weak | `rgba(235,95,90,.15)` / `.42` | Category score -1 or lower / -2 or lower |

- **Type:** Barlow Semi Condensed with aligned digits, 16 px base. Ship the font files with the app
  so it works offline.
- **Category strength:** filled cells in tables and in the nine-cell strip.
- **Trade:** give, get, then the result panel on the right.
- **Shape:** thin lines and few boxes. Only the result panel gets its own surface.
- **Light theme:** later. Colors are tokens, so it can be added without touching the pages.
- **Photos and team logos:** left out for now. They carry licensing questions if this goes public.

Accessibility: text contrast of at least 4.5:1 on every tint, full keyboard use, and no meaning
carried by color alone. Strips have text labels for screen readers.

## Wording to correct

These lines no longer match the pipeline and shouldn't be carried over:

- Rookies page: "This season's games so far are not used yet." The Current view does use them.
- Rankings page: bench minutes "are what remains after each team's top nine." That was the old
  method; the current one is `mpg_weighted`.
- README: the same top-nine description, that rookies get replacement-level stats, and that trades
  ignore current injuries and games already played.

## Order

1. Done: direction chosen (Arena).
2. Tokens, table, category strip and player picker: the pieces every page shares.
3. Pages in the order given in the architecture plan.
