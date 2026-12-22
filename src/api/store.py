"""What the API reads and saves: projection files (read only) and the user's teams.

Projections reload when their file changes. If a changed file can't be read, the last good
copy stays in use. Team saves rewrite the whole file, so each one runs under a lock.
"""

import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from league_store import League, load_league, save_league
from player_data import read_out_for_season, read_players, read_rookie_details

log = logging.getLogger(__name__)


class NoProjections(Exception):
    """There is no readable projections file for a view."""


@dataclass(frozen=True)
class Projections:
    players: pd.DataFrame
    updated_at: datetime


class _FileCache:
    """Keeps what `read` returned until one of the files changes."""

    def __init__(self, paths: list[Path], read):
        self.paths, self.read = paths, read
        self.stamp, self.value = None, None
        self.lock = threading.Lock()

    def get(self):
        with self.lock:
            stamp = tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in self.paths)
            if self.stamp != stamp:
                try:
                    self.value = self.read()
                    self.stamp = stamp
                except Exception:
                    if self.stamp is None:
                        raise
                    log.exception("Could not read %s; using the last good copy", self.paths)
            return self.value


class DataStore:
    def __init__(self, data_dir: Path):
        processed, raw = data_dir / "processed", data_dir / "raw"
        self.paths = {
            "current": processed / "projections_by_team.csv",
            "preseason": processed / "projections_preseason.csv",
        }
        self._players = {
            view: _FileCache([path], lambda path=path, view=view: Projections(
                read_players(path, view.capitalize()),
                datetime.fromtimestamp(path.stat().st_mtime),
            ))
            for view, path in self.paths.items()
        }
        out = processed / "out_for_season.csv"
        self._out = _FileCache([out], lambda: read_out_for_season(out))
        rookie_files = {
            "college": processed / "college_stats.csv",
            "ages": raw / "rookie_ages.csv",
            "positions": raw / "player_positions.csv",
        }
        self._rookies = _FileCache(
            list(rookie_files.values()), lambda: read_rookie_details(rookie_files)
        )

    def views(self) -> list[str]:
        return [view for view, path in self.paths.items() if path.exists()]

    def projections(self, view: str = "current") -> Projections:
        try:
            return self._players[view].get()
        except Exception as error:
            if self.paths[view].exists():
                log.exception("Could not read the %s projections", view)
                message = f"The {view} projections file can't be read. Run python src/project.py."
            else:
                message = f"There are no {view} projections yet. Run python src/project.py."
            raise NoProjections(message) from error

    def players(self, view: str = "current") -> pd.DataFrame:
        return self.projections(view).players

    def out_for_season(self) -> pd.DataFrame:
        return self._out.get()

    def rookie_details(self) -> pd.DataFrame:
        return self._rookies.get()


class TeamStore:
    def __init__(self, league_dir: Path):
        self.path = league_dir / "teams.json"
        self.legacy_path = league_dir / "my_team.json"
        self.lock = threading.Lock()
        # league_store reports an unreadable file only once (it moves the file aside), so
        # keep the message until the next save.
        self.problem: str | None = None

    def _load(self) -> League:
        league = load_league(self.path, self.legacy_path)
        self.problem = league.problem or self.problem
        league.problem = self.problem
        return league

    def read(self) -> League:
        with self.lock:
            return self._load()

    @contextmanager
    def change(self):
        """Load the teams, let the caller change them, then save. An error saves nothing."""
        with self.lock:
            league = self._load()
            yield league
            save_league(league, self.path)
            self.problem = league.problem = None
