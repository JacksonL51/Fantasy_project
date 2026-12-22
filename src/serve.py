"""Starts the app on this computer, at http://localhost:8600.

    python src/serve.py          uses your real saved teams
    python src/serve.py --dev    uses a separate copy of them on port 8601, and restarts on
                                 code changes

The --dev copy is data/league_dev, made from your teams the first time. Delete that folder to
start again from a fresh copy.

`python src/serve.py --write-schema` updates web/openapi.json after the API changes; then run
`npm run types` in web/ to update the frontend's types.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import uvicorn

SRC = Path(__file__).resolve().parent
LEAGUE_DIR = SRC.parent / "data" / "league"
DEV_LEAGUE_DIR = SRC.parent / "data" / "league_dev"
SCHEMA_PATH = SRC.parent / "web" / "openapi.json"


def schema_text() -> str:
    from api.main import create_app

    return json.dumps(create_app().openapi(), indent=2) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the fantasy app.")
    parser.add_argument("--dev", action="store_true", help="use a copy of your teams")
    parser.add_argument("--port", type=int, help="8600, or 8601 with --dev")
    parser.add_argument("--write-schema", action="store_true", help="update web/openapi.json")
    options = parser.parse_args()
    if options.write_schema:
        SCHEMA_PATH.write_text(schema_text(), encoding="utf-8", newline="\n")
        print(f"Wrote {SCHEMA_PATH}. Now run npm run types in web/.")
        return
    if options.dev:
        if not DEV_LEAGUE_DIR.exists():
            if LEAGUE_DIR.exists():
                shutil.copytree(LEAGUE_DIR, DEV_LEAGUE_DIR)
            else:
                DEV_LEAGUE_DIR.mkdir(parents=True)
        os.environ["FANTASY_LEAGUE_DIR"] = str(DEV_LEAGUE_DIR)
        print(f"Using a copy of your teams in {DEV_LEAGUE_DIR}")
    # Its own port, so the frontend being worked on never reaches your real teams.
    port = options.port or (8601 if options.dev else 8600)
    print(f"Open http://localhost:{port}")
    uvicorn.run(
        "api.main:create_app",
        factory=True,
        app_dir=str(SRC),
        host="127.0.0.1",  # this computer only
        port=port,
        reload=options.dev,
        reload_dirs=[str(SRC)] if options.dev else None,
    )


if __name__ == "__main__":
    main()
