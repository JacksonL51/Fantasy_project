import { expect, test, type APIRequestContext, type Page } from "@playwright/test";

const ids = (from: number, count: number) => Array.from({ length: count }, (_, i) => from + i);
const savedTeams = async (request: APIRequestContext) => (await request.get("/api/teams")).json();
const addTeam = (request: APIRequestContext, name: string, roster: number[]) =>
  request.post("/api/teams", { data: { name, roster, league_size: 10 } });
const roster = (page: Page) => page.getByRole("region", { name: "Roster" });

let errors: string[];
test.beforeEach(async ({ page, request }) => {
  for (const team of (await savedTeams(request)).teams) await request.delete(`/api/teams/${team.id}`);
  errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
});
test.afterEach(() => expect(errors).toEqual([]));

test("rankings: several teams, search and the address", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("200 players")).toBeVisible();
  await page.getByRole("button", { name: /Team filter/ }).click();
  await page.getByRole("checkbox", { name: "BOS" }).check();
  await expect(page.getByText("67 of 200 players")).toBeVisible();
  await page.getByRole("checkbox", { name: "DEN" }).check();
  await expect(page.getByText("134 of 200 players")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "Team filter: BOS, DEN" })).toBeFocused();
  await page.reload();
  await expect(page.getByText("134 of 200 players")).toBeVisible();
  await page.getByLabel("Filter by name").fill("nobody");
  await page.getByRole("button", { name: "Clear filters" }).click();
  await expect(page.getByText("200 players")).toBeVisible();
  await expect(page).toHaveURL("/");
});

test("player details open from a name, from search and from a link", async ({ page }) => {
  await page.goto("/?team=DEN");
  await page.getByRole("button", { name: "Player 1", exact: true }).click();
  const panel = page.getByRole("dialog", { name: "Player details" });
  await expect(panel.getByRole("heading", { name: "Player 1 DEN" })).toBeVisible();
  await expect(panel.getByText("Since preseason")).toBeVisible();
  await expect(panel.getByText("Draft and college")).toBeVisible();
  await page.reload();
  await expect(panel).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(panel).toBeHidden();
  await expect(page).toHaveURL("/?team=DEN");

  await page.goto("/my-team");
  await expect(page.getByRole("button", { name: "New team" })).toBeVisible();
  await page.keyboard.press("/");
  await page.getByRole("combobox", { name: "Player name" }).fill("player 19");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Enter");
  await expect(panel).toBeVisible();
  await expect(page).toHaveURL(/my-team\?player=\d+/);
  await panel.getByRole("button", { name: "Close" }).click();
  await expect(panel).toBeHidden();
  await page.goto("/?player=999999");
  await expect(panel.getByRole("alert")).toBeVisible();
});

test("rookies: draft filter and the college table", async ({ page }) => {
  await page.goto("/rookies");
  await expect(page.getByText("2 rookies", { exact: true })).toBeVisible();
  await page.getByLabel("Draft", { exact: true }).selectOption("drafted");
  await expect(page.getByText("1 of 2 rookies")).toBeVisible();
  await page.getByRole("button", { name: "Draft and college" }).click();
  await expect(page.getByRole("row", { name: /Player 1 DEN 7/ })).toBeVisible();
});

test("my team: build an unsaved team, save it, and undo changes", async ({ page, request }) => {
  await page.goto("/my-team");
  await page.getByRole("button", { name: "New team" }).click();
  await page.getByLabel("Team name").fill("Mine");
  await page.getByLabel("Search players to add").fill("player 150");
  await page.getByRole("button", { name: "Add Player 150" }).click();
  await expect(roster(page).getByText("1 of 13")).toBeVisible();
  await expect(page.getByLabel("Search players to add")).toHaveValue("");
  expect((await savedTeams(request)).teams).toEqual([]);
  await page.reload();
  await expect(roster(page).getByText("1 of 13")).toBeVisible();

  await page.getByRole("button", { name: "Save team" }).click();
  await expect(page.getByText("Changes save automatically.")).toBeVisible();
  await page.getByLabel("Teams in league").selectOption("12");
  await expect.poll(async () => (await savedTeams(request)).teams[0]).toMatchObject({
    name: "Mine", league_size: 12, roster: [1150],
  });

  await roster(page).getByRole("button", { name: "Remove Player 150" }).click();
  await expect(roster(page).getByText("0 of 13")).toBeVisible();
  await page.getByRole("button", { name: "Undo" }).click();
  await expect.poll(async () => (await savedTeams(request)).teams[0].roster).toEqual([1150]);
});

test("my team: quick adds all count, up to a full roster", async ({ page, request }) => {
  await addTeam(request, "Quick", ids(1000, 9));
  await page.goto("/my-team");
  const add = page.getByRole("region", { name: "Add players" }).getByRole("button", { name: /^Add/ });
  await add.first().waitFor();
  // Click faster than the server answers.
  for (let i = 0; i < 6; i++)
    await add.first().evaluate((button: HTMLButtonElement) => button.click());
  await expect(page.getByText("Your roster is full at 13.")).toBeVisible();
  await expect.poll(async () => (await savedTeams(request)).teams[0].roster.length).toBe(13);
  await expect(roster(page).getByText("13 of 13")).toBeVisible();
});

test("my team: names must be unique, and a deleted team comes back", async ({ page, request }) => {
  await addTeam(request, "One", [1000]);
  await addTeam(request, "Two", [1001, 5000]);
  await page.goto("/my-team");
  await expect(page.getByText("Hurt Player is out for the season")).toBeVisible();
  const name = page.getByLabel("Team name");
  await name.fill("one");
  await name.press("Enter");
  await expect(page.locator("#name-problem")).toContainText(/already/i);
  await name.fill("Renamed");
  await name.press("Enter");
  await expect(page.getByText("Changes save automatically.")).toBeVisible();
  await page.getByRole("button", { name: "Delete team" }).click();
  await expect(page.getByLabel("Team", { exact: true }).locator("option")).toHaveText(["One"]);
  await page.getByRole("button", { name: "Undo" }).click();
  await expect
    .poll(async () => (await savedTeams(request)).teams.map((t: { name: string }) => t.name))
    .toEqual(["One", "Renamed"]);
  await expect(name).toHaveValue("Renamed");
});

test("my team: a change that can't be saved says so and goes back", async ({ page, request }) => {
  await addTeam(request, "Solid", [1000, 1001]);
  await page.goto("/my-team");
  await expect(roster(page).getByText("2 of 13")).toBeVisible();
  await page.route("**/api/teams/*", (route) =>
    route.fulfill({ status: 500, json: { detail: "The disk is full." } }),
  );
  await page.getByRole("button", { name: "Add Player 2", exact: true }).click();
  await expect(page.getByText("Not saved. The disk is full.")).toBeVisible();
  await expect(roster(page).getByText("2 of 13")).toBeVisible();
});

test("trade: an uneven trade, kept in the address", async ({ page, request }) => {
  await addTeam(request, "Trader", ids(1010, 13));
  await page.goto("/trade");
  await expect(page.getByRole("heading", { name: "Pick the players" })).toBeVisible();
  await page.getByRole("checkbox", { name: /Player 10 / }).check();
  await page.getByLabel("Search players to add").fill("player 0");
  await page.getByRole("button", { name: "Add Player 0", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Helps your team" })).toBeVisible();
  await page.getByRole("button", { name: "Add Player 2", exact: true }).click();
  await expect(page.getByText(/over the limit, so this assumes you drop Player \d+/)).toBeVisible();
  await page.reload();
  await expect(page.getByText(/this assumes you drop/)).toBeVisible();

  const table = page.getByRole("table", { name: "Players in the trade" });
  await expect(table.getByRole("rowheader", { name: "Average" })).toHaveCount(1);
  await page.getByRole("button", { name: "Season totals" }).click();
  await expect(table.getByRole("rowheader", { name: "Change" })).toBeVisible();
  await expect(table.getByRole("rowheader", { name: "Average" })).toHaveCount(0);
  await page.getByRole("button", { name: "Start over" }).click();
  await expect(page.getByRole("heading", { name: "Pick the players" })).toBeVisible();
});

test("trade: fast clicks all count", async ({ page, request }) => {
  await addTeam(request, "Fast", ids(1010, 5));
  await page.goto("/trade");
  const add = page.getByRole("region", { name: "You get" }).getByRole("button", { name: /^Add/ });
  await add.first().waitFor();
  await page.evaluate(async () => {
    const gap = () => new Promise((done) => setTimeout(done)); // as separate clicks arrive
    for (let i = 0; i < 3; i++) {
      document.querySelector<HTMLElement>("[data-add]")!.click();
      await gap();
    }
    for (const box of document.querySelectorAll<HTMLElement>("input[type=checkbox]")) {
      box.click();
      await gap();
    }
  });
  await expect(page.getByRole("region", { name: "You get" }).getByRole("button", { name: /^Remove/ })).toHaveCount(3);
  await expect(page.getByRole("checkbox", { checked: true })).toHaveCount(5);
});

for (const path of ["/", "/rookies", "/rookies?stats=college", "/my-team", "/trade?give=1010&get=1000,1001", "/?player=1001"])
  test(`nothing runs off the side: ${path}`, async ({ page, request }) => {
    await addTeam(request, "Wide", [...ids(1010, 12), 5000]);
    await page.goto(path);
    await page.getByRole("table").first().waitFor();
    for (const width of [1400, 1024, 840, 761, 375]) {
      await page.setViewportSize({ width, height: 800 });
      await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => setTimeout(done, 50))));
      const extra = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      );
      expect.soft(extra, `${width}px`).toBeLessThanOrEqual(0);
    }
  });
