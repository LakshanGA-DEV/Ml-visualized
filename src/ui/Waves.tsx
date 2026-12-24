// The wire landscape at the foot of the sidebar. Drawn once per size; it does not animate.
import { useEffect, useRef } from 'react'

export default function Waves() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const cv = ref.current, ctx = cv?.getContext('2d')
    if (!cv || !ctx) return
    const draw = () => {
      const b = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1), W = b.width, H = b.height
      if (!W || !H) return
      cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      const hill = (x: number, c: number, s: number, h: number) => h * Math.exp(-((x - c) ** 2) / (2 * s * s))
      const sheet = (rows: number, y0: number, dy: number, f: (x: number, t: number) => number, col: (t: number) => string, dots: string) => {
        const pts = Array.from({ length: rows }, (_, r) => Array.from({ length: 41 }, (_, i) => { const x = i / 40, t = r / (rows - 1); return [x * W, y0 + dy * t - f(x, t) * H] as const }))
        pts.forEach((row, r) => { ctx.strokeStyle = col(r / (rows - 1)); ctx.lineWidth = r === 0 ? 1.8 : 0.7; ctx.shadowBlur = r === 0 ? 9 : 0; ctx.shadowColor = dots; ctx.beginPath(); row.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); ctx.stroke() })
        ctx.shadowBlur = 0; ctx.lineWidth = 0.4; ctx.strokeStyle = col(0.7)
        for (let i = 0; i < 41; i += 2) { ctx.beginPath(); pts.forEach((row, r) => (r ? ctx.lineTo(row[i][0], row[i][1]) : ctx.moveTo(row[i][0], row[i][1]))); ctx.stroke() }
        ctx.fillStyle = dots; pts.forEach((row, r) => { if (r % 2 === 0) row.forEach((q, i) => { if (i % 2 === r % 4 / 2) ctx.fillRect(q[0] - 0.6, q[1] - 0.6, 1.2, 1.2) }) })
      }
      sheet(13, H * 0.42, H * 0.2, (x, t) => (1 - t * 0.75) * (hill(x, 0.43, 0.1, 0.36) + hill(x, 0.2, 0.09, 0.14) + hill(x, 0.8, 0.12, 0.12)), t => `rgba(36,170,255,${0.75 - t * 0.6})`, '#3cd0ff')
      sheet(15, H * 0.58, H * 0.26, (x, t) => (1 - t * 0.8) * (hill(x, 0.7, 0.13, 0.2) - hill(x, 0.42, 0.14, 0.12) + hill(x, 0.05, 0.12, 0.06)), t => `rgba(255,60,214,${0.95 - t * 0.75})`, '#ff62dc')
      ctx.strokeStyle = 'rgba(150,60,230,.18)'; ctx.lineWidth = 0.7
      for (let k = 0; k < 7; k++) { const y = H * 0.84 + (H * 0.16 * k) / 6; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke() }
      for (let k = -6; k <= 6; k++) { ctx.beginPath(); ctx.moveTo(W / 2 + k * 14, H * 0.84); ctx.lineTo(W / 2 + k * 44, H); ctx.stroke() }
    }
    const ro = new ResizeObserver(draw)
    ro.observe(cv)
    return () => ro.disconnect()
  }, [])
  return <canvas ref={ref} className="waves" aria-hidden="true" />
}
