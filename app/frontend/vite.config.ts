import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

// https://vitejs.dev/config/
export default defineConfig(({ mode }) => {
  const api = new URL(loadEnv(mode, '.', 'VITE_').VITE_API_URL || 'http://localhost:8000/api').origin;
  // Production builds only allow the app's own scripts and calls to the API (security register SEC-09).
  // Not in dev: Vite's hot reload injects an inline script.
  const csp = `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; `
    + `connect-src 'self' ${api}; object-src 'none'; base-uri 'self'; form-action 'self'`;
  return {
    appType: 'spa',
    plugins: [
      react(),
      {
        name: 'content-security-policy',
        apply: 'build',
        transformIndexHtml: (html: string) =>
          html.replace('<head>', `<head>\n    <meta http-equiv="Content-Security-Policy" content="${csp}" />`),
      },
    ],
    server: {
      port: 5173,
      host: true,
    },
  };
});
