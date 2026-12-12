import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

// base './' + HashRouter keeps the build working on GitHub Pages under any repo path.
export default defineConfig({
  base: './',
  plugins: [react()],
  worker: { format: 'es' },
  test: { environment: 'node', include: ['tests/**/*.test.{ts,tsx}'] },
})
