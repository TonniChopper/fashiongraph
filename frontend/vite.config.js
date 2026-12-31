import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";

const page = (path) => fileURLToPath(new URL(path, import.meta.url));

// Dev server proxies the API routes → the FastAPI backend (same paths the
// production single-origin build uses), so the frontend code is identical in both.
const API = "^/(agent|analyze|compose|shop|route|house|boards|health|inspire|image|street|cutout|uploads|profile|taste|bootstrap)";
export default defineConfig({
  plugins: [react()],
  // Two pages: the landing page at / and the canvas at /canvas/.
  build: { rollupOptions: { input: { main: page("./index.html"), canvas: page("./canvas/index.html") } } },
  server: {
    port: 5173,
    proxy: {
      [API]: { target: "http://localhost:8000", changeOrigin: true },
    },
  },
});
