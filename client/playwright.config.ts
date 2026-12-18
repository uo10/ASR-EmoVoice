import { defineConfig } from '@playwright/test'
export default defineConfig({
  testDir: 'tests/e2e',
  outputDir: 'playwright-report',
  workers: 1,
  timeout: 60000,
  expect: { timeout: 7000 },
  reporter: 'list',
})
