"""Builds the API and serves the built frontend from web/dist. Run it with `python src/serve.py`.

It is for this computer only: there is no login. Requests that name another host are
refused, so a web page elsewhere can't reach it by pointing its own address at this machine.
"""

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from api.routes import analysis, players, teams
from api.store import DataStore, NoProjections, TeamStore

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
WEB_DIR = DATA_DIR.parent / "web" / "dist"
LEAGUE_DIR_VARIABLE = "FANTASY_LEAGUE_DIR"


NOT_BUILT = """<!doctype html><title>NBA Fantasy Projections</title>
<h1>The app isn't built yet</h1>
<p>Run <code>npm install</code> and <code>npm run build</code> in the <code>web</code> folder,
then reload this page.</p>"""


def _serve_frontend(app: FastAPI, web_dir: Path) -> None:
    """Send the app for any page address, so reloading or bookmarking a page works."""
    app.mount("/assets", StaticFiles(directory=web_dir / "assets", check_dir=False))

    @app.get("/{path:path}", include_in_schema=False)
    def page(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "There's nothing at this API address.")
        index = web_dir / "index.html"
        if not index.exists():
            return HTMLResponse(NOT_BUILT, status_code=503)
        # Always check for a new build. The files it points to have unique names.
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


def create_app(
    data_dir: Path | None = None, league_dir: Path | None = None, web_dir: Path | None = None
) -> FastAPI:
    """`league_dir` falls back to FANTASY_LEAGUE_DIR, then to the real teams in data/league."""
    data_dir = data_dir or DATA_DIR
    league_dir = league_dir or Path(os.environ.get(LEAGUE_DIR_VARIABLE) or DATA_DIR / "league")
    app = FastAPI(title="NBA fantasy projections")
    app.state.data = DataStore(data_dir)
    app.state.teams = TeamStore(league_dir)
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    for routes in (players, teams, analysis):
        app.include_router(routes.router, prefix="/api")

    @app.exception_handler(NoProjections)
    def no_projections(_: Request, error: NoProjections) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=503)

    _serve_frontend(app, web_dir or WEB_DIR)  # last: it answers every other address

    return app
