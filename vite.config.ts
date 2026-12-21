import { defineConfig, configDefaults } from 'vitest/config';

// The demo app lives in app/; the engine library is imported from src/.
// WGSL kernel files are loaded as raw strings (?raw) so "view kernel source"
// renders the shipped artifact verbatim.
export default defineConfig({
  root: 'app',
  publicDir: '../public',
  build: {
    outDir: '../dist',
    emptyOutDir: true,
    target: 'es2022',
    rollupOptions: {
      input: {
        main: `${import.meta.dirname}/app/index.html`,
      },
    },
  },
  test: {
    // Vitest configuration. Unit/integration/e2e suites live under tests/ at the
    // repo root — anchor discovery there (the Vite `root` above targets the app
    // build, not the tests). WebGPU-dependent suites require a browser provider
    // (Chrome/Dawn); see tests/setup/webgpu.ts and the test:* npm scripts.
    root: import.meta.dirname,
    include: ['tests/**/*.test.ts'],
    // GPU kernel suites run in a browser (WebGPU) via vitest.gpu.config.ts — keep
    // them out of the node runner.
    exclude: [...configDefaults.exclude, '**/*.gpu.test.ts'],
    environment: 'node',
    globals: true,
    setupFiles: ['tests/setup/webgpu.ts'],
  },
});
