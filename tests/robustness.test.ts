import { expect, it } from 'vitest'
import { ALGOS, defaultParams, runAlgo } from '../src/engine/registry'
import type { Pt } from '../src/engine/types'

// Performance budget: traces cross the worker boundary on every run, so keep them small.
it('every default trace stays under 500 KB and computes in under 1 s', () => {
  for (const a of ALGOS) {
    const t = runAlgo(a.id, undefined, defaultParams(a))
    const kb = JSON.stringify(t).length / 1024
    expect(kb, `${a.id} trace size`).toBeLessThan(500)
    expect(t.ms, `${a.id} compute time`).toBeLessThan(1000)
  }
})

const EDGE: Record<string, unknown[]> = {
  labeled: [
    [{ x: 0, y: 0, label: 0 }, { x: 1, y: 1, label: 1 }, { x: 0, y: 1, label: 0 }, { x: 1, y: 0, label: 1 }],
    Array.from({ length: 10 }, () => ({ x: 1, y: 1, label: 0 })).concat([{ x: 1, y: 1, label: 1 }]),
    Array.from({ length: 12 }, (_, i) => ({ x: i * 1e5, y: -i * 1e5, label: i % 2 })),
    Array.from({ length: 12 }, (_, i) => ({ x: i, y: i, label: 3 * (i % 2) + 1 })),
  ],
  points: [
    [{ x: 0, y: 0 }, { x: 1, y: 1 }, { x: 2, y: 2 }, { x: 3, y: 3 }],
    Array.from({ length: 8 }, () => ({ x: 2, y: 2 })),
    Array.from({ length: 10 }, (_, i) => ({ x: 5, y: i })),
    Array.from({ length: 12 }, (_, i) => ({ x: i * 1e6, y: i * 1e6 })),
  ],
  values: [[1, 1, 1, 1, 1, 1, 1, 1], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], [-5, 1e6, 3, 0, 0, 2, 1, 7]],
  table: [{ columns: ['a', 'b'], rows: [[1, null], [null, 2], [3, 3]] }, { columns: ['a'], rows: [[0], [null], [0]] }],
  transactions: [[['a'], ['a'], ['b'], ['b']], [['x', 'y'], ['x', 'y'], ['x', 'y'], ['x', 'y']]],
  ratings: [[[5, null], [null, 1]], [[1, 1, 1], [1, 1, 1]]],
  grid: [{ rows: 3, cols: 3, walls: [], pits: [], goal: [0, 0], start: [2, 2] }, { rows: 3, cols: 3, walls: [[1, 0], [1, 1], [1, 2]], pits: [], goal: [0, 0], start: [2, 2] }],
}

// Awkward inputs: tiny data, duplicates, one class, huge numbers, empty text, max settings.
it('no algorithm crashes, hangs or emits NaN on edge-case inputs', () => {
  const bad: string[] = []
  for (const a of ALGOS) {
    for (const [k, d] of (EDGE[a.data] ?? [null]).entries()) {
      const variants = [defaultParams(a), Object.fromEntries(a.params.map(p => [p.key, p.type === 'range' ? p.max : p.type === 'select' ? p.options[p.options.length - 1].value : '']))]
      for (const [v, params] of variants.entries()) {
        try {
          const t0 = Date.now()
          const t = runAlgo(a.id, d as Pt[] | null ?? undefined, params)
          const dt = Date.now() - t0
          JSON.stringify(t, (_kk, val) => { if (typeof val === 'number' && !Number.isFinite(val)) throw new Error('non-finite'); if (typeof val === 'string' && val !== 'NaN' && /NaN|Infinity|undefined/.test(val)) throw new Error('bad text: ' + val.slice(0, 60)); return val })
          if (t.frames.length === 0) bad.push(`${a.id} case${k} v${v}: no frames`)
          if (dt > 3000) bad.push(`${a.id} case${k} v${v}: slow ${dt}ms`)
        } catch (e) { bad.push(`${a.id} case${k} v${v}: ${(e as Error).message.slice(0, 90)}`) }
      }
    }
  }
  expect(bad).toEqual([])
})
