// Seeded randomness and the small amount of linear algebra the tracers need.
import type { Pt, XY } from './types'

export function rng(seed: number) {
  let a = (seed >>> 0) || 1
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  let spare: number | null = null
  const normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s }
    let u = 0, v = 0
    while (u === 0) u = next()
    v = next()
    const m = Math.sqrt(-2 * Math.log(u))
    spare = m * Math.sin(2 * Math.PI * v)
    return m * Math.cos(2 * Math.PI * v)
  }
  const int = (n: number) => Math.floor(next() * n)
  const shuffle = <T>(arr: T[]) => {
    const a2 = arr.slice()
    for (let i = a2.length - 1; i > 0; i--) { const j = int(i + 1); [a2[i], a2[j]] = [a2[j], a2[i]] }
    return a2
  }
  return { next, normal, int, shuffle }
}
export type Rng = ReturnType<typeof rng>

export const sum = (a: number[]) => a.reduce((s, v) => s + v, 0)
export const mean = (a: number[]) => (a.length ? sum(a) / a.length : 0)
export const variance = (a: number[]) => { const m = mean(a); return a.length ? mean(a.map(v => (v - m) ** 2)) : 0 }
export const std = (a: number[]) => Math.sqrt(variance(a))
export const median = (a: number[]) => quantile(a, 0.5)
export function quantile(a: number[], q: number) {
  if (!a.length) return 0
  const s = a.slice().sort((x, y) => x - y)
  const pos = (s.length - 1) * q
  const lo = Math.floor(pos), hi = Math.ceil(pos)
  return s[lo] + (s[hi] - s[lo]) * (pos - lo)
}
export const dot = (a: number[], b: number[]) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s }
export const dist2 = (ax: number, ay: number, bx: number, by: number) => (ax - bx) ** 2 + (ay - by) ** 2
export const sigmoid = (z: number) => 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, z))))
export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))
export const r = (v: number, d = 3) => { const f = 10 ** d; return Math.round(v * f) / f }
export const argmax = (a: number[]) => a.reduce((bi, v, i) => (v > a[bi] ? i : bi), 0)
export const range = (n: number) => Array.from({ length: n }, (_, i) => i)

/** R² with sklearn's convention for a constant target: 1 if perfect, else 0 (never NaN). */
export function r2score(y: number[], pred: number[]) {
  const m = mean(y)
  const sse = y.reduce((s, v, i) => s + (v - pred[i]) ** 2, 0), sst = y.reduce((s, v) => s + (v - m) ** 2, 0)
  if (sst < 1e-12) return sse < 1e-12 ? 1 : 0
  return 1 - sse / sst
}

/** Solve A x = b by Gauss-Jordan with partial pivoting (small systems only). */
export function solve(A: number[][], b: number[]): number[] {
  const n = b.length
  const M = A.map((row, i) => [...row, b[i]])
  for (let c = 0; c < n; c++) {
    let p = c
    for (let i = c + 1; i < n; i++) if (Math.abs(M[i][c]) > Math.abs(M[p][c])) p = i
    ;[M[c], M[p]] = [M[p], M[c]]
    const d = M[c][c] || 1e-12
    for (let j = c; j <= n; j++) M[c][j] /= d
    for (let i = 0; i < n; i++) {
      if (i === c) continue
      const f = M[i][c]
      for (let j = c; j <= n; j++) M[i][j] -= f * M[c][j]
    }
  }
  return M.map(row => row[n])
}

/** Least squares with optional ridge penalty (intercept column not penalised when firstFree). */
export function lstsq(X: number[][], y: number[], ridge = 0, firstFree = true): number[] {
  const d = X[0]?.length ?? 0
  const A = Array.from({ length: d }, () => new Array(d).fill(0))
  const b = new Array(d).fill(0)
  for (let i = 0; i < X.length; i++) {
    for (let j = 0; j < d; j++) {
      b[j] += X[i][j] * y[i]
      for (let k = 0; k < d; k++) A[j][k] += X[i][j] * X[i][k]
    }
  }
  for (let j = firstFree ? 1 : 0; j < d; j++) A[j][j] += ridge
  for (let j = 0; j < d; j++) A[j][j] += 1e-9
  return solve(A, b)
}

export const polyRow = (x: number, deg: number) => range(deg + 1).map(k => x ** k)
export const polyEval = (w: number[], x: number) => w.reduce((s, c, k) => s + c * x ** k, 0)

export function extent(pts: Pt[], pad = 0.12): { x: XY; y: XY } {
  if (!pts.length) return { x: [0, 1], y: [0, 1] }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity
  for (const p of pts) { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y) }
  const dx = (x1 - x0) || 1, dy = (y1 - y0) || 1
  return { x: [x0 - dx * pad, x1 + dx * pad], y: [y0 - dy * pad, y1 + dy * pad] }
}

/** Evaluate a classifier on a grid for decision-region shading. */
export function regionGrid(x: XY, y: XY, fn: (px: number, py: number) => number, nx = 36, ny = 26) {
  const cells: number[] = []
  for (let j = 0; j < ny; j++) {
    const py = y[0] + ((j + 0.5) / ny) * (y[1] - y[0])
    for (let i = 0; i < nx; i++) {
      const px = x[0] + ((i + 0.5) / nx) * (x[1] - x[0])
      cells.push(fn(px, py))
    }
  }
  return { nx, ny, cells }
}

export const sampleCurve = (x: XY, fn: (v: number) => number, n = 80): XY[] =>
  range(n + 1).map(i => { const v = x[0] + (i / n) * (x[1] - x[0]); return [v, fn(v)] as XY })

export function accuracy(y: number[], p: number[]) {
  let c = 0
  for (let i = 0; i < y.length; i++) if (y[i] === p[i]) c++
  return y.length ? c / y.length : 0
}
