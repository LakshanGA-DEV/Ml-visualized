// The surface on the home page is real: two Gaussian class densities, and the white curve is where they are equal.
import { useEffect, useRef } from 'react'
import { rng } from '../engine/math'

const A = { x: -0.24, y: -0.94, h: 1.36, s: 0.6 }, B = { x: 0.42, y: 0.98, h: 1.12, s: 0.54 }, R = 2.05, N = 58
const bump = (q: typeof A, x: number, y: number) => q.h * Math.exp(-((x - q.x) ** 2 + (y - q.y) ** 2) / (2 * q.s * q.s))
const height = (x: number, y: number) => bump(A, x, y) + bump(B, x, y)
const side = (x: number, y: number) => bump(A, x, y) - bump(B, x, y)

const boundaryPoints = (() => {
  // walk along x and bisect for the y where both densities are equal
  const out: [number, number][] = []
  for (let i = 0; i <= 70; i++) {
    const x = -R + (2 * R * i) / 70
    let lo = -R, hi = R
    if (side(x, lo) * side(x, hi) > 0) continue
    for (let k = 0; k < 30; k++) { const m = (lo + hi) / 2; if (side(x, lo) * side(x, m) <= 0) hi = m; else lo = m }
    out.push([x, (lo + hi) / 2])
  }
  return out
})()
const dots = (() => {
  const g = rng(8), out: { x: number; y: number; c: number }[] = []
  while (out.length < 26) { const q = out.length % 2 ? B : A, x = q.x + g.normal() * 0.5, y = q.y + g.normal() * 0.5; if (Math.abs(x) < 1.75 && Math.abs(y) < 1.75 && (side(x, y) > 0) === (q === A) && out.every(o => Math.hypot(o.x - x, o.y - y) > 0.24)) out.push({ x, y, c: q === A ? 0 : 1 }) }
  return out
})()

export default function HeroScene() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const cv = ref.current, ctx = cv?.getContext('2d')
    if (!cv || !ctx) return
    const still = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    let W = 0, H = 0, raf = 0, last = 0, yaw = -Math.PI / 4, drag: number | null = null, spin = 0, visible = true
    const draw = () => {
      const S = Math.min(W / 7.15, H / 5.1), cx = W * 0.5, cy = H * 0.63, cs = Math.cos(yaw), sn = Math.sin(yaw), tilt = 0.45
      const pr = (x: number, y: number, z: number): [number, number, number] => { const a = x * cs - y * sn, b = x * sn + y * cs; return [cx + a * S, cy + b * S * tilt - z * S * 1.5, b] }
      ctx.clearRect(0, 0, W, H)
      // rings under the surface
      ctx.lineCap = 'round'
      const ring = (r: number, dy: number, a: number, w: number) => { const g = ctx.createLinearGradient(cx - r * S, 0, cx + r * S, 0); g.addColorStop(0, `rgba(214,50,255,${a})`); g.addColorStop(0.55, `rgba(80,70,220,${a * 0.35})`); g.addColorStop(1, `rgba(30,226,255,${a})`); ctx.strokeStyle = g; ctx.lineWidth = w; ctx.beginPath(); ctx.ellipse(cx, cy + dy, r * S, r * S * 0.25, 0, 0, Math.PI * 2); ctx.stroke() }
      ctx.shadowBlur = 14; ctx.shadowColor = '#b43cff'; ring(3.12, 0.62 * S, 0.9, 2.4); ctx.shadowBlur = 0; ring(3.16, 1 * S, 0.3, 1.3)
      const glow = ctx.createRadialGradient(cx, cy, 0, cx, cy, 2.4 * S)
      glow.addColorStop(0, 'rgba(96,60,255,.28)'); glow.addColorStop(1, 'rgba(96,60,255,0)'); ctx.fillStyle = glow; ctx.fillRect(0, 0, W, H)
      // surface: quads from back to front, then a dot at each corner
      const cells: { i: number; j: number; d: number }[] = []
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) { const x = -R + (2 * R * (i + 0.5)) / N, y = -R + (2 * R * (j + 0.5)) / N; cells.push({ i, j, d: x * sn + y * cs }) }
      cells.sort((a, b) => a.d - b.d)
      const P: [number, number, number][][] = Array.from({ length: N + 1 }, (_, i) => Array.from({ length: N + 1 }, (_, j) => { const x = -R + (2 * R * i) / N, y = -R + (2 * R * j) / N; return pr(x, y, height(x, y)) }))
      const dotR = Math.max(0.6, S / 100)
      for (const { i, j } of cells) {
        const x = -R + (2 * R * (i + 0.5)) / N, y = -R + (2 * R * (j + 0.5)) / N, z = height(x, y), a = side(x, y) > 0, warm = Math.max(0, Math.min(1, ((x + y) * Math.SQRT1_2 - 1.45) / 1.2)) * (a ? 0 : 1), l = Math.min(1, 0.32 + z * 0.62)
        ctx.fillStyle = a ? `rgb(${4 + 6 * l},${22 + 62 * l},${54 + 92 * l})` : `rgb(${34 + 92 * l + 60 * warm},${10 + 20 * l + 44 * warm},${62 + 92 * l - 74 * warm})`
        const q = [P[i][j], P[i + 1][j], P[i + 1][j + 1], P[i][j + 1]]
        ctx.beginPath(); q.forEach((v, k) => (k ? ctx.lineTo(v[0], v[1]) : ctx.moveTo(v[0], v[1]))); ctx.closePath(); ctx.fill()
        ctx.fillStyle = a ? `rgba(${40 + 60 * l},${190 + 60 * l},255,${0.35 + 0.65 * l})` : warm > 0.05 ? `rgba(255,${110 + 90 * warm},${235 - 190 * warm},${0.45 + 0.5 * l})` : `rgba(${225 + 30 * l},${60 + 60 * l},255,${0.4 + 0.6 * l})`
        ctx.fillRect(P[i][j][0] - dotR, P[i][j][1] - dotR, 2 * dotR, 2 * dotR)
      }
      // edges, boundary, data points
      const edge = (f: (t: number) => [number, number], c0: string, c1: string) => { ctx.beginPath(); const s = pr(...f(0), height(...f(0))), e = pr(...f(1), height(...f(1))); for (let k = 0; k <= 50; k++) { const [x, y] = f(k / 50), q = pr(x, y, height(x, y)); if (k) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]) } const g = ctx.createLinearGradient(s[0], s[1], e[0], e[1]); g.addColorStop(0, c0); g.addColorStop(1, c1); ctx.strokeStyle = g; ctx.lineWidth = 1.6; ctx.stroke() }
      edge(t => [-R, -R + 2 * R * t], '#23e2ff', '#d9a8ff'); edge(t => [-R + 2 * R * t, R], '#e49bff', '#ffb93c')
      // a point is hidden when some surface nearer to the viewer covers it
      const hidden = (x: number, y: number, z: number) => { const own = pr(x, y, z)[1]; for (let k = 1; k <= 40; k++) { const u = x + 0.07 * k * sn, v = y + 0.07 * k * cs; if (Math.abs(u) > R || Math.abs(v) > R) return false; if (pr(u, v, height(u, v))[1] < own - 2) return true } return false }
      ctx.beginPath()
      let pen = false
      boundaryPoints.forEach(([x, y]) => { const z = height(x, y) + 0.015, q = pr(x, y, z); if (hidden(x, y, z)) { pen = false; return } if (pen) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); pen = true })
      ctx.strokeStyle = 'rgba(236,226,255,.95)'; ctx.lineWidth = 3; ctx.shadowBlur = 16; ctx.shadowColor = '#c9a6ff'; ctx.stroke(); ctx.shadowBlur = 0
      for (const d of dots) { if (hidden(d.x, d.y, height(d.x, d.y) + 0.05)) continue; const q = pr(d.x, d.y, height(d.x, d.y) + 0.05), r = Math.max(2.4, S / 13.5); ctx.fillStyle = d.c ? '#ff5fbd' : '#27f0ee'; ctx.shadowBlur = 10; ctx.shadowColor = ctx.fillStyle; ctx.beginPath(); ctx.arc(q[0], q[1], r, 0, 7); ctx.fill() }
      ctx.shadowBlur = 0
      // the label points at the highest visible part of the boundary
      const top = boundaryPoints.filter(([x, y]) => !hidden(x, y, height(x, y) + 0.015)).map(([x, y]) => pr(x, y, height(x, y))).reduce((a, b) => (b[1] < a[1] ? b : a)), lx = W * 0.608, ly = H * 0.165
      ctx.strokeStyle = 'rgba(60,220,255,.9)'; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(top[0], top[1]); ctx.stroke()
      ctx.fillStyle = '#5af3ff'; ctx.beginPath(); ctx.arc(top[0], top[1], 5, 0, 7); ctx.fill()
    }
    const size = () => { const b = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1); W = b.width; H = b.height; cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); if (W && H) draw() }
    const loop = (t: number) => {
      raf = requestAnimationFrame(loop)
      if (!visible || document.hidden || t - last < 40) return // 25 frames per second is plenty
      const dt = Math.min(0.1, (t - last) / 1000); last = t
      if (drag === null) { spin += dt; yaw = base + 0.1 * Math.sin(spin * 0.45) }
      draw()
    }
    let base = yaw
    const down = (e: PointerEvent) => { drag = e.clientX; cv.setPointerCapture(e.pointerId) }
    const move = (e: PointerEvent) => { if (drag === null) return; yaw += (e.clientX - drag) * 0.007; drag = e.clientX; if (still) draw() }
    const up = () => { if (drag !== null) { drag = null; base = yaw - 0.1 * Math.sin(spin * 0.45) } }
    const ro = new ResizeObserver(size), io = new IntersectionObserver(([e]) => { visible = e.isIntersecting })
    ro.observe(cv); io.observe(cv); size()
    cv.addEventListener('pointerdown', down); cv.addEventListener('pointermove', move); cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up)
    if (!still) raf = requestAnimationFrame(loop)
    return () => { cancelAnimationFrame(raf); ro.disconnect(); io.disconnect(); cv.removeEventListener('pointerdown', down); cv.removeEventListener('pointermove', move); cv.removeEventListener('pointerup', up); cv.removeEventListener('pointercancel', up) }
  }, [])
  return (
    <div className="hero-scene">
      <canvas ref={ref} role="img" aria-label="Two hills show how likely each class is. The glowing line between them is the decision boundary, where both are equally likely." />
      <span className="scene-label">Decision Boundary</span>
    </div>
  )
}
