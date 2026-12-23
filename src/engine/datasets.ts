// Synthetic datasets. Every generator is seeded so a run can be replayed exactly.
import { rng } from './math'
import type { GridData, Pt, TableData } from './types'

const R = (v: number) => Math.round(v * 100) / 100

export function blobs(n: number, k: number, seed: number, spread = 0.7, labeled = true): Pt[] {
  const g = rng(seed)
  const centers = Array.from({ length: k }, (_, i) => {
    const a = (i / k) * Math.PI * 2 + g.next() * 0.6
    return [Math.cos(a) * 3, Math.sin(a) * 3]
  })
  return Array.from({ length: n }, (_, i) => {
    const c = i % k
    return { x: R(centers[c][0] + g.normal() * spread), y: R(centers[c][1] + g.normal() * spread), label: labeled ? c : undefined }
  })
}

/** Two interlocking arcs. `even` spreads points along each arc, so no random gap cuts a moon in half. */
export function moons(n: number, seed: number, noise = 0.15, even = false): Pt[] {
  const g = rng(seed)
  return Array.from({ length: n }, (_, i) => {
    const c = i % 2
    const t = (even ? (Math.floor(i / 2) + g.next()) / Math.ceil(n / 2) : g.next()) * Math.PI
    const x = c === 0 ? Math.cos(t) : 1 - Math.cos(t)
    const y = c === 0 ? Math.sin(t) : 0.5 - Math.sin(t)
    return { x: R(x * 2 + g.normal() * noise * 2), y: R(y * 2 + g.normal() * noise * 2), label: c }
  })
}

export function rings(n: number, seed: number): Pt[] {
  const g = rng(seed)
  return Array.from({ length: n }, (_, i) => {
    const c = i % 2
    const rad = (c === 0 ? 1 : 2.6) + g.normal() * 0.25
    const a = g.next() * Math.PI * 2
    return { x: R(Math.cos(a) * rad), y: R(Math.sin(a) * rad), label: c }
  })
}

export function xor(n: number, seed: number): Pt[] {
  const g = rng(seed)
  return Array.from({ length: n }, () => {
    const x = g.next() * 4 - 2, y = g.next() * 4 - 2
    return { x: R(x), y: R(y), label: x * y > 0 ? 1 : 0 }
  })
}

export function linearish(n: number, seed: number, slope = 1.4, icpt = 1, noise = 1, outliers = 0): Pt[] {
  const g = rng(seed)
  const pts = Array.from({ length: n }, () => {
    const x = g.next() * 8 - 1
    return { x: R(x), y: R(slope * x + icpt + g.normal() * noise) }
  })
  for (let i = 0; i < outliers && i < n; i++) pts[i * 3 % n].y = R(pts[i * 3 % n].y + 12 + g.next() * 6)
  return pts
}

export function wave(n: number, seed: number, noise = 0.35): Pt[] {
  const g = rng(seed)
  return Array.from({ length: n }, () => {
    const x = g.next() * 6
    return { x: R(x), y: R(Math.sin(x) * 2 + 0.3 * x + g.normal() * noise) }
  }).sort((a, b) => a.x - b.x)
}

export function twoClassOverlap(n: number, seed: number, gap = 1.6, ratio = 0.5): Pt[] {
  const g = rng(seed)
  return Array.from({ length: n }, () => {
    const c = g.next() < ratio ? 1 : 0
    return { x: R(g.normal() + (c ? gap : -gap) * 0.7), y: R(g.normal() + (c ? gap : -gap) * 0.4), label: c }
  })
}

export function series(n: number, seed: number, season = 12, trend = 0.08, noise = 0.6): number[] {
  const g = rng(seed)
  return Array.from({ length: n }, (_, t) => R(10 + trend * t + 2.2 * Math.sin((2 * Math.PI * t) / season) + g.normal() * noise))
}

export function values1d(n: number, seed: number, outliers = 3): number[] {
  const g = rng(seed)
  const v = Array.from({ length: n }, () => R(50 + g.normal() * 8))
  for (let i = 0; i < outliers; i++) v[i * 5 % n] = R(g.next() < 0.5 ? 95 + g.next() * 10 : 8 + g.next() * 6)
  return v
}

export function missingTable(seed: number, n = 10): TableData {
  const g = rng(seed)
  const rows = Array.from({ length: n }, () => {
    const age = Math.round(22 + g.next() * 40)
    const income = Math.round(25 + age * 0.9 + g.normal() * 8)
    const score = Math.round(55 + g.normal() * 12)
    return [age, income, score] as (number | null)[]
  })
  ;[[1, 1], [3, 0], [4, 2], [6, 1], [8, 1], [7, 2]].forEach(([i, j]) => { if (i < n) rows[i][j] = null })
  return { columns: ['age', 'income_k', 'score'], rows }
}

export function ratingsMatrix(seed: number): (number | null)[][] {
  const g = rng(seed)
  const U = Array.from({ length: 6 }, () => [g.next() * 2, g.next() * 2])
  const V = Array.from({ length: 7 }, () => [g.next() * 2, g.next() * 2])
  return U.map(u => V.map(v => {
    const s = Math.max(1, Math.min(5, Math.round(1 + u[0] * v[0] + u[1] * v[1])))
    return g.next() < 0.35 ? null : s
  }))
}

export const groceries = (): string[][] => [
  ['bread', 'milk'], ['bread', 'diapers', 'beer', 'eggs'], ['milk', 'diapers', 'beer', 'cola'],
  ['bread', 'milk', 'diapers', 'beer'], ['bread', 'milk', 'diapers', 'cola'], ['bread', 'milk', 'eggs'],
  ['milk', 'diapers', 'beer'], ['bread', 'beer'], ['bread', 'milk', 'diapers'], ['milk', 'cola'],
]

export function randomBaskets(n: number, seed: number): string[][] {
  const g = rng(seed)
  const items = ['tea', 'milk', 'bread', 'jam', 'eggs', 'rice', 'dal', 'curd', 'ghee', 'salt']
  return Array.from({ length: n }, () => items.filter(() => g.next() < 0.3)).map(b => (b.length ? b : ['tea']))
}

export function gridWorld(): GridData {
  return { rows: 4, cols: 5, walls: [[1, 1], [2, 3]], goal: [0, 4], pits: [[1, 4]], start: [3, 0] }
}
