import { test, expect, _electron as electron } from '@playwright/test'
import { mkdirSync } from 'node:fs'
test('Python Worker 载入本地 ASR，关闭窗口释放进程', async ({}, info) => {
  test.skip(process.env.EMOVOICE_LIVE_TEST !== '1', '需本机 Python 环境和语音权重')
  test.setTimeout(150000)
  const dir = info.outputPath('python-profile')
  mkdirSync(dir, { recursive: true })
  const app = await electron.launch({
    args: ['.'],
    env: {
      ...process.env,
      EMOVOICE_TEST_DIR: dir,
      EMOVOICE_MODE: 'python',
      HF_HUB_OFFLINE: '1',
      LLM_API_KEY: '',
    },
  })
  try {
    const page = await app.firstWindow()
    await expect(page.getByText('语音就绪', { exact: true })).toBeVisible({ timeout: 120000 })
  } finally {
    await app.close()
  }
})
