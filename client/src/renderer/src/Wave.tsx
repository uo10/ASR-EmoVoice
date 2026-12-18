import { useEffect, useRef, type RefObject } from 'react'
import css from './app.module.css'

const barCount = 12
const binsPerBar = 2

export function Wave({ bins, mode }: { bins: RefObject<number[]>; mode: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const levels = useRef(new Float32Array(barCount))

  useEffect(() => {
    const el = canvas.current!
    const ctx = el.getContext('2d')!
    let frame = 0
    let last = performance.now()

    const draw = (time: number) => {
      const dt = Math.max(0, Math.min(65, time - last))
      last = time
      const d = window.devicePixelRatio
      const w = el.clientWidth
      const h = el.clientHeight
      if (el.width !== Math.round(w * d) || el.height !== Math.round(h * d)) {
        el.width = Math.round(w * d)
        el.height = Math.round(h * d)
        ctx.setTransform(d, 0, 0, d, 0, 0)
      }
      ctx.clearRect(0, 0, w, h)
      const stroke = 4.5
      const margin = stroke / 2 + 1
      const spacing = (w - margin * 2) / (barCount - 1)
      ctx.lineWidth = stroke
      ctx.lineCap = 'round'
      ctx.strokeStyle = getComputedStyle(el).color
      ctx.beginPath()
      for (let i = 0; i < barCount; i++) {
        // Group all 24 log-spaced FFT bins into twelve RMS levels.
        let energy = 0
        for (let j = 0; j < binsPerBar; j++) {
          energy += (bins.current[i * binsPerBar + j] ?? 0) ** 2
        }
        const target =
          mode === 'transcribing'
            ? 0.46 + 0.35 * Math.cos(i * 0.92 - time * 0.006)
            : Math.sqrt(energy / binsPerBar)
        const current = levels.current[i]
        const tau = target > current ? 45 : 135
        const level = current + (target - current) * (1 - Math.exp(-dt / tau))
        levels.current[i] = level
        const half = 2 + level * (h / 2 - margin - 2)
        const x = margin + spacing * i
        if (spacing > stroke) {
          ctx.moveTo(x, h / 2 - half)
          ctx.lineTo(x, h / 2 + half)
        }
      }
      ctx.stroke()
      frame = requestAnimationFrame(draw)
    }
    frame = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(frame)
  }, [bins, mode])

  return <canvas ref={canvas} aria-hidden className={css.wave} />
}
