import { test, expect, _electron as electron } from '@playwright/test'
import { mkdirSync } from 'node:fs'
import { resolve } from 'node:path'
test('Python Worker 载入本地 ASR，关闭窗口释放进程', async ({}, info) => {
  test.skip(process.env.EMOVOICE_LIVE_TEST !== '1', '需本机 Python 环境和语音权重')
  const wav = process.env.EMOVOICE_LIVE_WAV
  test.setTimeout(wav ? 480000 : 150000)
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
    if (!wav) return

    // Drive the actual Python upload path without microphone or speaker access.
    await page.getByRole('button', { name: '关闭自动播报' }).click()
    await expect(page.getByRole('button', { name: '开启自动播报' })).toBeVisible()
    await app.evaluate(({ dialog }, path) => {
      dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [path] })
    }, resolve(wav))
    await page.getByRole('button', { name: '上传音频' }).click()
    await expect(page.getByRole('textbox')).toHaveValue(/\S/, { timeout: 170000 })
    await page.getByRole('button', { name: '确认发送' }).click()
    const panel = page.getByTestId('emotion-panel')
    await expect(panel).toBeVisible({ timeout: 170000 })
    await expect(panel.getByTestId('module-weights')).toBeVisible()
    await expect(panel.getByTestId('module-branches')).not.toContainText('不可用')
    for (const name of ['声学', '语义', '融合']) {
      const tab = panel.getByRole('tab', { name, exact: true })
      await expect(tab).toBeEnabled()
      await tab.click()
      await expect(tab).toHaveAttribute('aria-selected', 'true')
      await expect(panel.locator('[data-top]')).toHaveCount(7)
      await expect(panel.locator('[data-top="true"]')).toHaveCount(1)
    }
    await expect(page.locator('article')).toHaveCount(2)
  } finally {
    await app.close()
  }
})
