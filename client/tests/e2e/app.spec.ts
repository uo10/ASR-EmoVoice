import { test, expect, _electron as electron } from '@playwright/test'
import { mkdirSync } from 'node:fs'

test('录音、上传、情绪分析可视化开关、校对、播报、会话隔离与持久化', async ({}, info) => {
  const dir = info.outputPath('profile')
  mkdirSync(dir, { recursive: true })
  const app = await electron.launch({
    args: ['.'],
    env: { ...process.env, EMOVOICE_MODE: 'mock', EMOVOICE_TEST_DIR: dir },
  })
  try {
    const page = await app.firstWindow()
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(e.message))
    const button = (name: string) => page.getByRole('button', { name, exact: true })
    const capture = async (name: string) => {
      await page.waitForTimeout(500)
      await page.screenshot({ path: info.outputPath(name + '.png') })
    }
    await expect(button('开始录音')).toBeEnabled()
    await expect(button('上传音频')).toBeEnabled()
    const uploadBox = await button('上传音频').boundingBox()
    const micBox = await button('开始录音').boundingBox()
    expect(uploadBox!.y).toBeLessThan(100)
    expect(uploadBox!.y).toBeLessThan(micBox!.y - 200)
    await expect(page.getByText('时刻准备')).toBeVisible()
    expect(await page.evaluate(() => typeof (window as any).require)).toBe('undefined')
    await expect(page.locator('body')).toHaveCSS('background-image', 'none')
    await expect(page.locator('main canvas')).toHaveCount(0)
    await capture('idle')

    await button('开始录音').click()
    await capture('recording')
    const bars = await page
      .locator('[data-state="recording"] canvas')
      .evaluate((el: HTMLCanvasElement) => {
        const pixels = el.getContext('2d')!.getImageData(0, Math.floor(el.height / 2), el.width, 1).data
        let count = 0
        for (let i = 3; i < pixels.length; i += 4) {
          if (pixels[i] > 128 && (i === 3 || pixels[i - 4] <= 128)) count++
        }
        return count
      })
    expect(bars).toBe(12)
    const spectrum = await page.locator('[data-state="recording"] canvas').boundingBox()
    const cancel = await button('取消').boundingBox()
    const gap = cancel!.x - spectrum!.x - spectrum!.width
    expect(gap).toBeGreaterThan(0)
    expect(gap).toBeLessThan(24)
    await button('取消').click()

    await button('开始录音').click()
    await button('结束录音').click()
    await expect(page.locator('[data-state="transcribing"]')).toBeVisible()
    await button('取消').click()
    await expect(button('开始录音')).toBeVisible()

    // Local audio file upload flow
    await app.evaluate(({ dialog }) => {
      dialog.showOpenDialog = async () => ({
        canceled: false,
        filePaths: ['C:\\mock\\demo-voice.wav'],
      })
    })
    await button('上传音频').click()
    await expect(page.getByRole('textbox')).toHaveValue(/海边/)
    await expect(page.getByText('demo-voice.wav')).toBeVisible()
    await capture('review')
    await button('确认发送').click()
    await expect(button('停止播报')).toBeVisible()

    // Verify all 4 emotion analysis modules render
    const panel = page.getByTestId('emotion-panel')
    await expect(panel).toBeVisible()
    await expect(panel.getByTestId('module-uncertainty')).toBeVisible()
    await expect(panel.getByTestId('module-branches')).toBeVisible()
    await expect(panel.getByTestId('module-weights')).toBeVisible()
    await expect(panel.getByTestId('module-probabilities')).toBeVisible()
    await expect(panel.getByTestId('module-probabilities')).toContainText('开心')
    await expect(panel.getByTestId('module-probabilities')).toContainText('恐惧')
    await capture('playing')
    await button('停止播报').click()
    await expect(page.locator('article')).toHaveCount(2)

    // Switch probability source tab between fusion / acoustic / semantic
    await panel.getByRole('tab', { name: '声学' }).click()
    await expect(panel.getByRole('tab', { name: '声学' })).toHaveAttribute('aria-selected', 'true')
    await panel.getByRole('tab', { name: '语义' }).click()
    await expect(panel.getByRole('tab', { name: '语义' })).toHaveAttribute('aria-selected', 'true')
    await panel.getByRole('tab', { name: '融合' }).click()

    // Test toggleable display controls via toolbar popover
    await button('分析显示选项').click()
    const popover = page.getByRole('dialog', { name: '分析显示选项' })
    await expect(popover).toBeVisible()
    await button('分析显示选项').click()
    await expect(popover).toHaveCount(0)
    await button('分析显示选项').click()
    await popover.getByRole('switch', { name: '融合权重' }).click()
    await expect(panel.getByTestId('module-weights')).toHaveCount(0)
    await popover.getByRole('switch', { name: '七类情绪概率' }).click()
    await expect(panel.getByTestId('module-probabilities')).toHaveCount(0)
    await popover.getByRole('switch', { name: '情绪分析面板' }).click()
    await expect(page.getByTestId('emotion-panel')).toHaveCount(0)
    await expect(popover.getByRole('switch', { name: '声学与语义结果' })).toBeDisabled()
    // Turn back on all modules
    await popover.getByRole('switch', { name: '情绪分析面板' }).click()
    await popover.getByRole('switch', { name: '融合权重' }).click()
    await popover.getByRole('switch', { name: '七类情绪概率' }).click()
    await expect(panel.getByTestId('module-weights')).toBeVisible()
    await expect(panel.getByTestId('module-probabilities')).toBeVisible()
    await page.keyboard.press('Escape')

    // Second turn with conflict/uncertain state
    const review = async () => {
      await button('开始录音').click()
      await button('结束录音').click()
      await expect(page.getByRole('textbox')).toHaveValue(/今天/)
    }
    await review()
    await page.getByRole('textbox').fill('语气和语义有点冲突，状态不太确定。')
    await page.keyboard.press('Enter')
    await expect(button('停止播报')).toBeVisible()
    await expect(page.getByTestId('emotion-panel')).toContainText('高冲突')
    await expect(page.getByTestId('emotion-panel')).toContainText('不确定')
    await capture('conflict')
    await button('停止播报').click()
    await expect(button('开始录音')).toBeVisible()
    await expect(page.locator('article')).toHaveCount(2)

    await button('全部消息').click()
    await expect(page.locator('article')).toHaveCount(4)
    const latest = page.locator('article').last()
    await expect(latest).toBeInViewport({ ratio: 0.95 })
    await button('返回聚焦').click()
    await expect(page.locator('article')).toHaveCount(2)

    await page.keyboard.press('Control+n')
    await expect(page.getByText('时刻准备')).toBeVisible()
    await review()
    await button('确认发送').click()
    await button('今天天气不错，想去海边散散步。').click()
    await page.waitForTimeout(1400)
    await expect(button('开始录音')).toBeVisible()
    await expect(page.locator('article')).toHaveCount(2)
    await expect(page.getByTestId('emotion-panel')).toBeVisible()

    // Reload persistence (messages + saved EmotionAnalysis + display toggles)
    await page.reload()
    await expect(page.locator('article')).toHaveCount(2)
    await expect(page.getByTestId('emotion-panel')).toBeVisible()

    // Settings dialog switches
    await button('设置').click()
    await page.getByRole('switch', { name: '自动播报回复' }).click()
    await button('关闭设置').click()
    await expect(button('开启自动播报')).toBeVisible()

    // Compact window check
    await app.evaluate(({ BrowserWindow }) => BrowserWindow.getAllWindows()[0].setSize(800, 600))
    await button('收起侧栏').click()
    await button('展开侧栏').click()
    await review()
    await page.getByRole('textbox').fill('这一段转写用来核对小窗口中长句子的显示。'.repeat(22))
    await capture('compact')
    expect(await page.getByRole('textbox').evaluate((el) => el.scrollHeight > el.clientHeight)).toBe(
      true,
    )
    await button('确认发送').click()
    await expect(page.locator('article').last()).toContainText('我听到了')
    await expect(button('开始录音')).toBeVisible()
    await expect(page.locator('article')).toHaveCount(2)
    await capture('compact-reply')
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    await page.reload()
    await expect(page.locator('article')).toHaveCount(2)
    await expect.poll(() => latest.evaluate((article) => {
      const list = article.parentElement!.parentElement!
      return list.scrollHeight - list.scrollTop - list.clientHeight
    })).toBeLessThan(2)
    expect(errors).toEqual([])
  } finally {
    await app.close()
  }
})
