import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development, run `python src/serve.py --dev` alongside this for the API.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true, proxy: { "/api": "http://127.0.0.1:8601" } },
});
