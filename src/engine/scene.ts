// Small builders that keep the tracers short and consistent.
import { r } from './math'
import type { LegendItem, PPoint, Pt, Tone, XY } from './types'
import { classTone } from './types'

export const pts2scene = (pts: Pt[], extra?: (p: Pt, i: number) => Partial<PPoint>): PPoint[] =>
  pts.map((p, i) => ({ x: p.x, y: p.y, c: p.label ?? -1, ...(extra ? extra(p, i) : {}) }))

export const classLegend = (k: number, names?: string[]): LegendItem[] =>
  Array.from({ length: k }, (_, i) => ({ tone: classTone(i), label: names?.[i] ?? `class ${i}`, c: i }))

export const fmt = (v: number, d = 3) => (Number.isFinite(v) ? String(r(v, d)) : '—')

/** A signed term for equations: "+ 2.1" or "− 2.1". */
export const plus = (v: number) => `${v < 0 ? '−' : '+'} ${fmt(Math.abs(v))}`

/** Boundary line w0 + w1 x + w2 y = c clipped to the panel extent, as a path. */
export function boundary(w: number[], x: XY, y: XY, c = 0, tone: Tone = 'accent', dash = false) {
  if (Math.abs(w[2]) < 1e-9) {
    if (Math.abs(w[1]) < 1e-9) return null
    const xv = (c - w[0]) / w[1]
    return { pts: [[xv, y[0]], [xv, y[1]]] as XY[], tone, w: 2.5, dash }
  }
  const f = (xv: number) => (c - w[0] - w[1] * xv) / w[2]
  return { pts: [[x[0], f(x[0])], [x[1], f(x[1])]] as XY[], tone, w: 2.5, dash }
}
