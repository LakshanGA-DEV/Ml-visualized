import { scaleLinear } from 'd3-scale'
import type { Tone } from '../engine/types'
import { classTone } from '../engine/types'

const MAP: Record<Tone, string> = {
  c0: 'var(--c0)', c1: 'var(--c1)', c2: 'var(--c2)', c3: 'var(--c3)', c4: 'var(--c4)',
  accent: 'var(--gold)', cyan: 'var(--cyan)', muted: 'var(--muted)', ink: 'var(--chalk)', bad: 'var(--bad)', good: 'var(--good)',
}
export const toneVar = (t: Tone | undefined, fallback: Tone = 'ink') => MAP[t ?? fallback]
export const classColor = (c: number | undefined) => toneVar(classTone(c ?? -1))

// Raw hex versions for interpolated scales (CSS variables cannot be interpolated).
export const HEX = { c0: '#22d3ff', c1: '#ff4fc3', c2: '#3df0a0', mid: '#2b3578', low: '#1a2360', bad: '#ff5470', good: '#2fd98b' }

export const seqScale = (d: [number, number]) => scaleLinear<string>().domain(d).range([HEX.low, HEX.c0]).clamp(true)
export const divScale = (d: [number, number]) => {
  const m = Math.max(Math.abs(d[0]), Math.abs(d[1])) || 1
  return scaleLinear<string>().domain([-m, 0, m]).range([HEX.c1, HEX.mid, HEX.c0]).clamp(true)
}
export const valueScale = (d: [number, number]) => scaleLinear<string>().domain([d[0], (d[0] + d[1]) / 2, d[1]]).range([HEX.bad, HEX.mid, HEX.good]).clamp(true)

/** Dark text on bright cells, light text on dark ones. Accepts #rrggbb and rgb(). */
export function inkOn(c: string): string {
  const n = c.startsWith('#') ? [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16)) : (c.match(/\d+(\.\d+)?/g) ?? []).map(Number)
  if (n.length < 3) return 'var(--chalk)'
  const lin = n.slice(0, 3).map(v => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4 }), L = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
  return L > 0.2 ? '#070b24' : '#f4f5ff'
}

/** Class shapes: secondary encoding so identity never relies on colour alone. */
export function shapePath(c: number, r: number): string | null {
  const k = c < 0 ? -1 : c % 5
  if (k === 1) return `M${-r * 0.88},${-r * 0.88}h${r * 1.76}v${r * 1.76}h${-r * 1.76}Z`
  if (k === 2) return `M0,${-r * 1.15}L${r * 1.05},${r * 0.75}L${-r * 1.05},${r * 0.75}Z`
  if (k === 3) return `M0,${-r * 1.2}L${r * 1.2},0L0,${r * 1.2}L${-r * 1.2},0Z`
  if (k === 4) { const a = r * 0.42, b = r * 1.15; return `M${-a},${-b}h${2 * a}v${b - a}h${b - a}v${2 * a}h${-(b - a)}v${b - a}h${-2 * a}v${-(b - a)}h${-(b - a)}v${-2 * a}h${b - a}Z` }
  return null
}
