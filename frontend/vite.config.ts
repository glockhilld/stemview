import { defineConfig } from "vitest/config";
import { svelte } from "@sveltejs/vite-plugin-svelte";

// Dev: `npm run dev` serves the client on :5173 and proxies the API (REST + WebSocket) to a running
// `stemview serve` (STEMVIEW_URL, default http://127.0.0.1:9123). Build: static files in src/stemview/web/,
// served by the Python server at / (index.html) and /assets/.
declare const process: { env: Record<string, string | undefined> };   // no @types/node here
const target = process.env.STEMVIEW_URL ?? "http://127.0.0.1:9123";
// the one proxy event used below (its node types are not installed)
interface ProxyEvents { on(ev: "proxyReqWs", fn: (req: { setHeader(name: string, value: string): void }) => void): void }

export default defineConfig({
  plugins: [svelte()],
  base: "/",
  // component tests (jsdom) need Svelte's browser build: mount() is server-only otherwise
  resolve: process.env.VITEST ? { conditions: ["browser"] } : undefined,
  build: { outDir: "../src/stemview/web", emptyOutDir: true, target: "es2022", sourcemap: true },
  worker: { format: "es" },
  server: {
    proxy: {
      "/api": {
        target, ws: true, changeOrigin: true,
        // The server's WebSocket origin check compares Origin with Host; changeOrigin rewrites only Host, so the
        // upgrade request must also claim the target's origin (dev only: the built client is same-origin).
        configure(proxy) {
          const origin = new URL(target).origin;
          (proxy as unknown as ProxyEvents).on("proxyReqWs", (req) => { req.setHeader("origin", origin); });
        },
      },
    },
  },
  test: { environment: "jsdom", include: ["src/**/*.test.ts"] },
});
