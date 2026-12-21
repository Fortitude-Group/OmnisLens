import { defineConfig } from 'vite';

// The visualiser builds into the server crate's assets folder, where rust-embed bakes it
// into the `oil` binary. Relative asset URLs keep it working from any mount point.
export default defineConfig({
  root: import.meta.dirname,
  base: './',
  publicDir: `${import.meta.dirname}/public`,
  build: {
    outDir: `${import.meta.dirname}/../../crates/omnis-lens-server/assets`,
    // README.txt in the assets folder must survive a rebuild, so only our own output is cleared.
    emptyOutDir: false,
    target: 'es2022',
    chunkSizeWarningLimit: 900,
  },
  server: { port: 5173 },
});
