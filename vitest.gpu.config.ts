import { defineConfig } from 'vitest/config';

// Browser-mode Vitest config for WGSL kernel tests. Runs in headless Chromium
// (Playwright) so `navigator.gpu` is real. SwiftShader is enabled as a software
// fallback so correctness golden tests run even without a hardware adapter in the
// headless context (deterministic, if slower). Run via `pnpm test:gpu`.
export default defineConfig({
  // Allow the browser test server to read the converted weights under dist/ via /@fs/.
  server: { fs: { allow: [import.meta.dirname] } },
  // Inject the repo root (Node-side) so browser tests can build a /@fs/ path.
  define: { __REPO_ROOT__: JSON.stringify(import.meta.dirname.replace(/\\/g, '/')) },
  test: {
    root: import.meta.dirname,
    include: ['tests/**/*.gpu.test.ts'],
    browser: {
      enabled: true,
      provider: 'playwright',
      name: 'chromium',
      // Headed: headless Chromium refuses a WebGPU adapter on this box; a real
      // window uses the machine's confirmed-working Chrome WebGPU. Software
      // fallback stays enabled so it works without a discrete GPU.
      headless: false,
      providerOptions: {
        launch: {
          channel: 'chrome',
          args: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader'],
        },
      },
    },
  },
});
