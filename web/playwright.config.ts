import { existsSync } from "node:fs";
import { defineConfig } from "@playwright/test";

const PORT = 8611;
const VENV = "C:/Users/jacks/venv/Scripts/python.exe";
const python = process.env.FANTASY_PYTHON ?? (existsSync(VENV) ? VENV : "python");

/** Runs against its own server, with made-up players and teams, in the Chrome you have. */
export default defineConfig({
  testDir: "e2e",
  workers: 1, // the tests share one set of teams
  timeout: 15_000,
  reporter: "list",
  outputDir: "node_modules/.cache/playwright",
  use: { baseURL: `http://localhost:${PORT}`, channel: "chrome", viewport: { width: 1400, height: 900 } },
  webServer: {
    // Its own build, so testing never replaces the app you have open.
    command: `npx vite build --logLevel error --outDir node_modules/.cache/e2e --emptyOutDir && "${python}" e2e/server.py ${PORT} node_modules/.cache/e2e`,
    url: `http://localhost:${PORT}/api/meta`,
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
