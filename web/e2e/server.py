"""The app for the browser tests: made-up players and teams in a temporary folder.

Playwright starts it (see playwright.config.ts). It never reads or writes your saved teams.
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd
import uvicorn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from api.main import create_app  # noqa: E402
from test_api import fake_projections  # noqa: E402

port, web_dir = int(sys.argv[1]), Path(sys.argv[2])
with tempfile.TemporaryDirectory() as folder:
    processed = Path(folder) / "processed"
    processed.mkdir()
    players = fake_projections()
    players["TEAM_ABBREVIATION"] = [["BOS", "DEN", "LAL"][i % 3] for i in range(len(players))]
    # Two rookies: Player 1 was picked 7th and Player 4 went undrafted.
    players.loc[4, ["NO_PRIOR_DATA", "ROOKIE_PRIOR"]] = True
    players.to_csv(processed / "projections_by_team.csv", index=False)
    preseason = players.assign(TOTAL_PTS=players["TOTAL_PTS"].to_numpy()[::-1])
    preseason.to_csv(processed / "projections_preseason.csv", index=False)
    pd.DataFrame(
        {"PLAYER_ID": [5000], "PLAYER_NAME": ["Hurt Player"], "TEAM_ABBREVIATION": ["DEN"]}
    ).to_csv(processed / "out_for_season.csv", index=False)
    app = create_app(Path(folder), Path(folder) / "league", web_dir)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
