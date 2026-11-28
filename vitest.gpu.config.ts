import { defineConfig } from 'vitest/config';

// Real-GPU parity tests (Dawn node bindings via the `webgpu` package).
// Run with `npm run test:gpu`; they skip with a message when no adapter exists.
export default defineConfig({
  test: {
    globals: true,
    environment: 'node',
    include: ['tests/gpu/**/*.gpu.test.ts'],
    testTimeout: 120_000,
    hookTimeout: 60_000,
    // One worker keeps a single Dawn instance / device alive and avoids GPU contention.
    pool: 'forks',
    poolOptions: { forks: { singleFork: true } },
  },
});
