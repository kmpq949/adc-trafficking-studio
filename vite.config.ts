import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Supports both repository-based GitHub Pages (BASE_PATH=/adc-trafficking-studio/)
// and local/offline relative hosting (default './').
const base = process.env.VITE_BASE_PATH || './';

export default defineConfig({
  base,
  plugins: [react()],
  worker: {
    format: 'es',
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    chunkSizeWarningLimit: 5000,
    rollupOptions: {
      output: {
        manualChunks: {
          plotly: ['plotly.js-dist-min'],
          onnx: ['onnxruntime-web'],
          react: ['react', 'react-dom', 'lucide-react'],
        },
      },
    },
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
  },
  preview: {
    host: '127.0.0.1',
    port: 4173,
  },
});
