import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'node',
    include: ['tests/unit/**/*.test.ts', 'tests/integration/**/*.test.ts', 'validation/**/*.test.ts'],
    globals: false,
    testTimeout: 30000,
  },
});
