import { defineConfig, createLogger } from 'vite'
import react from '@vitejs/plugin-react'

const logger = createLogger()
const _logError = logger.error
logger.error = (msg, options) => {
  const code = options?.error?.code
  if (typeof msg === 'string' && msg.includes('ws proxy') && (code === 'ECONNREFUSED' || code === 'ECONNRESET')) {
    return
  }
  _logError(msg, options)
}

// https://vite.dev/config/
export default defineConfig({
  customLogger: logger,
  plugins: [react()],
  build: {
    target: 'esnext',
    cssCodeSplit: true,
    chunkSizeWarningLimit: 1000,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules')) {
            if (id.includes('lucide-react')) {
              return 'vendor-icons';
            }
            if (id.includes('/react/') || id.includes('/react-dom/') || id.includes('react/')) {
              return 'vendor-react';
            }
            return 'vendor';
          }
        }
      }
    }
  },
  server: {
    host: true,
    port: 5173,
    // Proxy /api to Flask (5000) and /ws to WebSocket server (5001) using 127.0.0.1 to avoid Windows IPv6 stall
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:5000',
        changeOrigin: true,
        secure: false,
      },
      '/ws': {
        target: 'ws://127.0.0.1:5001',
        ws: true,
        rewriteWsOrigin: true,
      }
    }
  }
})