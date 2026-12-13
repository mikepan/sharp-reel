import { defineConfig, loadEnv } from 'vite'

import { gsplatThreadedPack } from './vite-plugin-gsplat-thread'

// The Python server owns /api and the built assets; this dev server only
// proxies so `npm run dev` can hot-reload against a live backend.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '')
  // Default matches a bare `python -m webapp.server`; run-web.bat overrides it.
  const backendPort = env.SHARP_BACKEND_PORT || '8080'

  return {
    base: './',
    plugins: [gsplatThreadedPack()],
    // Serve gsplat through the normal pipeline so the patch applies in dev too.
    optimizeDeps: { exclude: ['gsplat'] },
    server: {
      port: 5173,
      strictPort: false,
      proxy: {
        '/api': {
          target: `http://127.0.0.1:${backendPort}`,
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
  }
})
