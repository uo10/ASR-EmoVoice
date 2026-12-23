import { defineConfig } from 'electron-vite'
import react from '@vitejs/plugin-react'
export default defineConfig({
  main: { build: { externalizeDeps: false } },
  preload: { build: { externalizeDeps: false } },
  renderer: {
    plugins: [
      react(),
      {
        name: 'dev-react-refresh',
        apply: 'serve',
        // React Refresh injects its bootstrap inline in development only.
        transformIndexHtml: (html) =>
          html.replace("script-src 'self'", "script-src 'self' 'unsafe-inline'"),
      },
    ],
    server: { host: '127.0.0.1' },
  },
})
