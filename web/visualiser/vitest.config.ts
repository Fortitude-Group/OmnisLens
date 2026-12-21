import { defineConfig } from 'vitest/config';

// The visualiser's own tests. They need no browser: the client and decoders only use
// DataView, TextDecoder and a fake socket.
export default defineConfig({
  test: {
    root: import.meta.dirname,
    include: ['test/**/*.test.ts'],
    environment: 'node',
    pool: 'threads',
    globals: true,
  },
});
