import { test, expect, _electron as electron } from '@playwright/test'
import { mkdirSync } from 'node:fs'

test('录音、校对、播报、会话隔离与持久化', async ({}, info) => {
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
    await expect(page.getByText('时刻准备')).toBeVisible()
    expect(await page.evaluate(() => typeof (window as any).require)).toBe('undefined')
    await expect(page.locator('body')).toHaveCSS('background-image', 'none')
    const mic = button('开始录音')
    await expect(mic.locator('svg')).toHaveCSS('color', 'rgb(0, 0, 0)')
    await expect(mic).toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
    await expect(mic.locator('..')).toHaveCSS('background-color', 'rgba(0, 0, 0, 0)')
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
    expect(gap).toBeLessThan(18)
    await button('取消').click()
    await button('开始录音').click()
    await button('结束录音').click()
    await expect(page.locator('[data-state="transcribing"]')).toBeVisible()
    await button('取消').click()
    await expect(button('开始录音')).toBeVisible()
    const review = async () => {
      await button('开始录音').click()
      await button('结束录音').click()
      await expect(page.getByRole('textbox')).toHaveValue(/今天/)
    }
    await review()
    await button('取消').click()
    await review()
    await page.getByRole('textbox').fill('想去海边散散步。')
    await capture('review')
    await button('确认发送').click()
    await expect(button('停止播报')).toBeVisible()
    await capture('playing')
    await button('停止播报').click()
    await expect(page.locator('article')).toHaveCount(2)
    await review()
    await page.keyboard.press('Enter')
    await expect(button('停止播报')).toBeVisible()
    await expect(button('开始录音')).toBeVisible()
    await expect(page.locator('article')).toHaveCount(2)
    await button('全部消息').click()
    await expect(page.locator('article')).toHaveCount(4)
    await page.keyboard.press('Control+n')
    await expect(page.getByText('时刻准备')).toBeVisible()
    await review()
    await button('确认发送').click()
    await button('想去海边散散步。').click()
    await page.waitForTimeout(1400)
    await expect(button('开始录音')).toBeVisible()
    await expect(page.locator('article')).toHaveCount(2)
    await page.reload()
    await expect(page.locator('article')).toHaveCount(2)
    await button('设置').click()
    await page.getByRole('switch').click()
    await button('关闭设置').click()
    await expect(button('开启自动播报')).toBeVisible()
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
    expect(errors).toEqual([])
  } finally {
    await app.close()
  }
})
