// Single list of every visualiser plus the function that turns (algo, data, params) into a Trace.
import * as adv from './algorithms/advanced'
import * as cls from './algorithms/classification'
import * as ens from './algorithms/ensembles'
import * as evl from './algorithms/evaluation'
import * as fnd from './algorithms/foundations'
import * as reg from './algorithms/regression'
import * as uns from './algorithms/unsupervised'
import type { Algo, AnyData, Params, Trace } from './types'
import { Rec } from './types'

const isAlgo = (v: unknown): v is Algo => !!v && typeof v === 'object' && 'run' in (v as object) && 'code' in (v as object)

export const ALGOS: Algo[] = [fnd, reg, cls, ens, uns, evl, adv].flatMap(m => Object.values(m).filter(isAlgo))
export const ALGO_BY_ID: Record<string, Algo> = Object.fromEntries(ALGOS.map(a => [a.id, a]))

/** Which algorithms visualise a topic code (first is the primary one). */
export function algosForTopic(code: string): Algo[] {
  return ALGOS.filter(a => a.topics.includes(code)).sort((a, b) => a.topics.indexOf(code) - b.topics.indexOf(code))
}

export function defaultParams(a: Algo): Params {
  return Object.fromEntries(a.params.map(p => [p.key, p.default]))
}

/** Clamp numbers into range and fall back to defaults so bad input can never crash a run. */
export function sanitizeParams(a: Algo, p: Params): Params {
  const out: Params = {}
  for (const s of a.params) {
    const v = p[s.key]
    if (s.type === 'range') {
      const n = Number(v)
      out[s.key] = Number.isFinite(n) ? Math.min(s.max, Math.max(s.min, n)) : s.default
    } else if (s.type === 'select') {
      out[s.key] = s.options.some(o => o.value === v) ? (v as string) : s.default
    } else out[s.key] = typeof v === 'string' ? v.slice(0, 400) : s.default
  }
  return out
}

export function runAlgo(id: string, data: AnyData | undefined, params: Params, record = true, seed = 7): Trace {
  const a = ALGO_BY_ID[id]
  if (!a) throw new Error(`Unknown algorithm "${id}"`)
  const d = data ?? a.presets[0]?.make(seed) ?? null
  const rec = new Rec(record)
  const t0 = performance.now()
  const res = a.run(d, sanitizeParams(a, params), rec)
  const ms = performance.now() - t0
  return { ...res, algoId: id, code: a.code, frames: rec.frames, truncated: rec.truncated, ms }
}

/** Time the un-recorded algorithm at each benchmark size (median of 3 runs). */
export function benchAlgo(id: string, params: Params, onPoint: (n: number, ms: number) => void, budgetMs = 4000) {
  const a = ALGO_BY_ID[id]
  if (!a) return
  const start = performance.now()
  for (const n of a.complexity.sizes) {
    const data = a.complexity.gen(n, 1)
    const times: number[] = []
    for (let k = 0; k < 3; k++) {
      const rec = new Rec(false)
      const t0 = performance.now()
      a.run(data ?? a.presets[0]?.make(1), sanitizeParams(a, params), rec)
      times.push(performance.now() - t0)
    }
    times.sort((x, y) => x - y)
    onPoint(n, times[1])
    if (performance.now() - start > budgetMs) break
  }
}
