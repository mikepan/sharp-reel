import { defineConfig } from 'vite'

// The Python server owns /api and the built assets; this dev server only
// proxies so `npm run dev` can hot-reload against a live backend.
export default defineConfig({
  base: './',
  server: {
    port: 5173,
    strictPort: false,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    target: 'es2022',
    sourcemap: true,
    assetsDir: 'assets',
  },
})
