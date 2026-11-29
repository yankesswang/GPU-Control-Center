import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Mirrors frontend/nginx.conf so `vite` / `vite preview` work without Docker
// (see scripts/start-native.sh).
declare const process: { env: Record<string, string | undefined> };
const api = process.env.GCC_API_TARGET ?? 'http://127.0.0.1:8088';
const mcp = process.env.GCC_MCP_TARGET ?? 'http://127.0.0.1:8090';
const port = Number(process.env.WEB_PORT ?? 5180);
const proxy = {
  '/api': api,
  '/v1': api,
  '^/docs$': api,
  '^/openapi.json$': api,
  '^/mcp$': { target: mcp, changeOrigin: true, xfwd: true },
};

export default defineConfig({
  plugins: [react()],
  server: { port, proxy },
  preview: { port, strictPort: true, proxy },
});
