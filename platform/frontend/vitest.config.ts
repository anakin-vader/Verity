import { defineConfig } from 'vitest/config';

// Vitest has its own Vite dependency. Keeping configurations separate avoids
// coupling incompatible plugin types while sharing the same JSX transform.
export default defineConfig({
  esbuild: { jsx: 'automatic' },
  test: { environment: 'jsdom', setupFiles: './src/test/setup.ts', css: false },
});
