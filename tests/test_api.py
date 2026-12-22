"""API tests. They use made-up players and a temporary folder, never the saved teams.

The last class checks the API against direct calls on the real projections, when they exist.
"""

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from api.main import DATA_DIR, create_app
from player_data import read_players
from project import write_csv_safely
from serve import SCHEMA_PATH, schema_text
from team_analysis import analyze_trade, evaluate_team, team_feedback

COUNTS = ["PTS", "FG3M", "REB", "AST", "STL", "BLK", "TOV"]
CATEGORIES = [*COUNTS, "FG", "FT"]


def fake_projections(count: int = 200) -> pd.DataFrame:
    """A projections file: stats fall with the player's number, with noise."""
    random = np.random.default_rng(1)
    strength = np.linspace(1.0, 0.3, count)
    gp = random.integers(60, 75, count)
    frame = pd.DataFrame({
        "PLAYER_ID": np.arange(1000, 1000 + count),
        "PLAYER_NAME": [f"Player {i}" for i in range(count)],
        "TEAM_ABBREVIATION": "DEN",
        "PROJECTED_GP": gp,
        "PROJECTED_MPG": 30.0,
        "PROJECTED_SEASON_MIN": 30.0 * gp,
        "NO_PRIOR_DATA": False, "STALE_DATA": False, "ROOKIE_PRIOR": False,
        "DRAFT_PICK": np.nan, "INJURY_STATUS": None, "RETURN_DATE": None,
        "GAMES_OUT_AHEAD": 0.0, "AS_OF": "2026-12-20",
        "ACTUAL_GP": 28, "ACTUAL_MIN": 840, "ROS_GP": gp - 28.0, "ROS_MPG": 30.0,
        "MINUTES_OBS_WEIGHT": 0.7,
    })
    bases = dict(PTS=1500, FG3M=150, REB=500, AST=300, STL=80, BLK=50, TOV=150,
                 FGM=550, FGA=1200, FTM=250, FTA=320)
    for stat, base in bases.items():
        frame[f"TOTAL_{stat}"] = (base * strength * random.uniform(0.85, 1.15, count)).round()
        frame[f"PROJ_{stat}"] = (frame[f"TOTAL_{stat}"] / gp).round(1)
    for key in ("FG", "FT"):
        frame[f"PROJ_{key}_PCT"] = (100 * frame[f"TOTAL_{key}M"] / frame[f"TOTAL_{key}A"]).round(1)
    frame.loc[0, "INJURY_STATUS"], frame.loc[0, "RETURN_DATE"] = "OUT", "2026-12-28"
    frame.loc[1, ["NO_PRIOR_DATA", "ROOKIE_PRIOR"]] = True
    frame.loc[1, "DRAFT_PICK"] = 7
    return frame


class ApiCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.current = self.root / "processed" / "projections_by_team.csv"
        self.teams_path = self.root / "league" / "teams.json"
        self.current.parent.mkdir()
        self.teams_path.parent.mkdir()
        fake_projections().to_csv(self.current, index=False)
        self.client = self.new_client()

    def new_client(self) -> TestClient:
        app = create_app(self.root, self.teams_path.parent)
        return TestClient(app, base_url="http://localhost")

    def post_trade(self, **changes):
        body = {"roster": list(range(1000, 1013)), "giving": [1005], "getting": [1050],
                "league_size": 10, **changes}
        return self.client.post("/api/analysis/trade", json=body)


class Players(ApiCase):
    def test_players_carry_notes_and_blank_values_as_null(self):
        body = self.client.get("/api/players").json()
        self.assertEqual(body["as_of"], "As of Dec 20, 2026")
        by_id = {p["id"]: p for p in body["players"]}
        self.assertEqual(len(by_id), 200)
        self.assertEqual(by_id[1000]["note"], "Out until Dec 28")
        self.assertEqual(by_id[1000]["injury"]["return_date"], "2026-12-28")
        self.assertIsNone(by_id[1002]["injury"])
        self.assertIsNone(by_id[1002]["draft_pick"])
        self.assertTrue(by_id[1001]["is_rookie"])
        self.assertEqual(by_id[1001]["draft_pick"], 7)

    def test_missing_files(self):
        self.assertEqual(self.client.get("/api/meta").json()["views"], ["current"])
        answer = self.client.get("/api/players?view=preseason")
        self.assertEqual(answer.status_code, 503)
        self.assertIn("project.py", answer.json()["detail"])
        self.assertEqual(self.client.get("/api/out-for-season").json(), [])
        self.assertEqual(self.client.get("/api/rookies/details").json(), [])

    def test_player_detail(self):
        body = self.client.get("/api/players/1002").json()
        self.assertEqual((body["played_gp"], body["minutes_this_season_weight"]), (28, 0.7))
        self.assertIsNone(body["preseason"])
        self.assertEqual(self.client.get("/api/players/5").status_code, 404)

    def test_new_file_is_picked_up_and_a_broken_one_keeps_the_last_good_copy(self):
        self.client.get("/api/players")
        write_csv_safely(fake_projections(150), self.current)
        self.assertEqual(len(self.client.get("/api/players").json()["players"]), 150)
        self.current.write_text("PLAYER_ID,PLAYER_NAME\n1,Half", encoding="utf-8")
        with self.assertLogs("api.store", "ERROR"):
            answer = self.client.get("/api/players")
        self.assertEqual(len(answer.json()["players"]), 150)

    def test_other_hosts_are_refused(self):
        answer = self.client.get("/api/meta", headers={"host": "example.com"})
        self.assertEqual(answer.status_code, 400)


class Frontend(ApiCase):
    def client_with(self, web_dir: Path) -> TestClient:
        return TestClient(
            create_app(self.root, self.teams_path.parent, web_dir), base_url="http://localhost"
        )

    def test_pages_get_the_app_and_api_mistakes_stay_errors(self):
        web = self.root / "dist"
        (web / "assets").mkdir(parents=True)
        (web / "index.html").write_text("the app", encoding="utf-8")
        (web / "assets" / "app.js").write_text("code", encoding="utf-8")
        (self.root / "secret.txt").write_text("private", encoding="utf-8")
        client = self.client_with(web)
        for address in ("/", "/my-team", "/..%2fsecret.txt"):
            self.assertEqual(client.get(address).text, "the app")
        self.assertEqual(client.get("/assets/app.js").text, "code")
        self.assertEqual(client.get("/assets/..%2f..%2fsecret.txt").status_code, 404)
        self.assertEqual(client.get("/api/nothing").status_code, 404)
        self.assertEqual(len(client.get("/api/players").json()["players"]), 200)

    def test_missing_build_explains_itself(self):
        answer = self.client_with(self.root / "none").get("/")
        self.assertEqual(answer.status_code, 503)
        self.assertIn("npm run build", answer.text)

    def test_the_frontend_types_match_the_api(self):
        self.assertEqual(
            json.loads(SCHEMA_PATH.read_text(encoding="utf-8")), json.loads(schema_text()),
            "Run python src/serve.py --write-schema, then npm run types in web/.",
        )


class Teams(ApiCase):
    def test_create_change_and_delete(self):
        league = self.client.post("/api/teams", json={"roster": [1000]}).json()
        self.assertEqual((league["teams"][0]["name"], league["next_name"]), ("Team1", "Team2"))
        team_id = league["teams"][0]["id"]
        self.assertEqual(league["active_id"], team_id)

        self.client.patch(f"/api/teams/{team_id}", json={"roster": [1000, 1001]})
        self.client.patch(f"/api/teams/{team_id}", json={"name": " Mine ", "league_size": 12})
        saved = json.loads(self.teams_path.read_text(encoding="utf-8"))["teams"]
        self.assertEqual(
            saved, [{"id": team_id, "name": "Mine", "league_size": 12, "roster": [1000, 1001]}]
        )
        self.assertEqual(self.client.delete(f"/api/teams/{team_id}").json()["teams"], [])
        self.assertEqual(self.client.delete(f"/api/teams/{team_id}").status_code, 404)

    def test_bad_changes_save_nothing(self):
        self.client.post("/api/teams", json={"name": "A"})
        self.client.post("/api/teams", json={"name": "B"})
        before = self.teams_path.read_bytes()
        for code, body in [
            (409, {"name": "a", "roster": [1000]}), (409, {"name": "  "}),
            (422, {"roster": [1000, 1000]}), (422, {"roster": list(range(14))}),
            (422, {"league_size": 40}), (422, {"rooster": []}),
        ]:
            with self.subTest(body=body):
                self.assertEqual(self.client.patch("/api/teams/2", json=body).status_code, code)
        self.assertEqual(self.client.put("/api/teams/active", json={"id": 9}).status_code, 404)
        self.assertEqual(self.teams_path.read_bytes(), before)

    def test_switching_the_active_team(self):
        self.client.post("/api/teams", json={})
        self.client.post("/api/teams", json={})
        self.assertEqual(self.client.put("/api/teams/active", json={"id": 1}).json()["active_id"], 1)

    def test_an_unreadable_file_is_kept_and_reported_until_the_next_save(self):
        self.teams_path.write_text("not json", encoding="utf-8")
        for _ in range(2):
            self.assertIn("Could not read", self.client.get("/api/teams").json()["problem"])
        self.assertEqual(self.teams_path.with_name("teams.unreadable.json").read_text(), "not json")
        self.assertIsNone(self.client.post("/api/teams", json={}).json()["problem"])

    def test_saves_at_the_same_time_all_survive(self):
        threads = [
            threading.Thread(target=self.client.post, args=("/api/teams",), kwargs={"json": {}})
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        names = {team["name"] for team in self.client.get("/api/teams").json()["teams"]}
        self.assertEqual(names, {f"Team{n}" for n in range(1, 9)})


class Analysis(ApiCase):
    def test_players_without_a_projection_are_left_out_and_named(self):
        body = self.client.post("/api/analysis/team", json={"roster": [1000, 5]}).json()
        self.assertEqual((body["size"], body["not_projected"]), (1, [5]))
        body = self.client.post("/api/analysis/team", json={"roster": []}).json()
        self.assertEqual((body["size"], body["categories"]), (0, []))

    def test_impossible_trades_are_refused(self):
        for changes in (
            {"giving": [], "getting": []}, {"giving": [1100]}, {"getting": [1001]},
            {"getting": [5]}, {"getting": [1050, 1050]}, {"league_size": 3},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(self.post_trade(**changes).status_code, 422)

    def test_uneven_trades(self):
        body = self.post_trade(getting=[1050, 1051]).json()
        self.assertEqual((len(body["dropped"]), body["replacements"]), (1, 0))
        self.assertIsNone(body["giving_average"])
        self.assertIsNotNone(body["getting_average"])
        self.assertEqual(self.post_trade(getting=[]).json()["replacements"], 1)
        # Giving everyone away for nothing still has an answer.
        self.assertEqual(
            self.post_trade(giving=list(range(1000, 1013)), getting=[]).json()["replacements"], 13
        )


@unittest.skipUnless(
    (DATA_DIR / "processed" / "projections_by_team.csv").exists(), "no real projections"
)
class MatchesPython(unittest.TestCase):
    """The API must give exactly what the Python functions give on the real projections."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.client = TestClient(create_app(league_dir=Path(folder.name)), base_url="http://localhost")
        cls.players = read_players(DATA_DIR / "processed" / "projections_by_team.csv")
        cls.ids = cls.players["PLAYER_ID"].tolist()

    def test_players(self):
        for view, file in (("current", "projections_by_team"), ("preseason", "projections_preseason")):
            path = DATA_DIR / "processed" / f"{file}.csv"
            if not path.exists():
                continue
            expected = read_players(path, view.capitalize())
            got = self.client.get(f"/api/players?view={view}").json()["players"]
            self.assertEqual([p["id"] for p in got], expected["PLAYER_ID"].tolist())
            columns = {"RANK": "rank", "VALUE": "value", "NOTE": "note", "PLAYER_NAME": "name",
                       "PROJECTED_GP": "gp", "PROJECTED_MPG": "mpg"}
            for column, field in columns.items():
                self.assertEqual([p[field] for p in got], expected[column].tolist(), column)
            for key in CATEGORIES:
                self.assertEqual([p["scores"][key] for p in got], expected[f"Z_{key}"].tolist())
            for key in COUNTS:
                self.assertEqual([p["per_game"][key] for p in got], expected[f"PROJ_{key}"].tolist())
                self.assertEqual([p["totals"][key] for p in got], expected[f"TOTAL_{key}"].tolist())
            for key in ("FG", "FT"):
                self.assertEqual(
                    [p["per_game"][key] for p in got], expected[f"PROJ_{key}_PCT"].tolist()
                )

    def test_team(self):
        roster = self.ids[3:160:13]
        report = evaluate_team(self.players, roster)
        body = self.client.post("/api/analysis/team", json={"roster": roster}).json()
        for field, column in (("total", "TOTAL"), ("per_game", "PER_GAME"), ("score", "SCORE")):
            self.assertEqual(
                [c[field] for c in body["categories"]], report.categories[column].tolist()
            )
        rows = self.players[self.players["PLAYER_ID"].isin(roster)]
        self.assertEqual(body["feedback"], team_feedback(report, rows))

    def test_trades(self):
        random = np.random.default_rng(7)
        for number in range(25):
            picked = [int(p) for p in random.choice(self.ids[:250], 17, replace=False)]
            roster, others = picked[:13], picked[13:]
            giving = roster[: random.integers(0, 4)]
            getting = others[: random.integers(1, 4)]
            size = int(random.integers(6, 17))
            with self.subTest(number=number):
                report = analyze_trade(self.players, roster, giving, getting, size)
                body = self.client.post("/api/analysis/trade", json={
                    "roster": roster, "giving": giving, "getting": getting, "league_size": size,
                }).json()
                for field in ("verdict", "overall_change", "value_out", "value_in", "improved",
                              "declined", "replacements"):
                    self.assertEqual(body[field], getattr(report, field), field)
                self.assertEqual(body["dropped"], report.dropped["PLAYER_ID"].tolist())
                self.assertEqual([c["move"] for c in body["categories"]], report.moves.tolist())
                for field, frame in (("before", report.before), ("after", report.after)):
                    self.assertEqual(
                        [c[field] for c in body["categories"]], frame["TOTAL"].tolist()
                    )


if __name__ == "__main__":
    unittest.main()
