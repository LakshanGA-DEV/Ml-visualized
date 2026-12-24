// Single list of every visualizer plus the function that turns (algo, data, params) into a Trace.
import * as adv from './algorithms/advanced'
import * as bas from './algorithms/basics'
import * as bst from './algorithms/boosting'
import * as cls from './algorithms/classification'
import * as cpt from './algorithms/concepts'
import * as ens from './algorithms/ensembles'
import * as evl from './algorithms/evaluation'
import * as fnd from './algorithms/foundations'
import * as mor from './algorithms/models-extra'
import * as reg from './algorithms/regression'
import * as uns from './algorithms/unsupervised'
import { extent } from './math'
import type { Algo, AnyData, Frame, ParamSpec, Params, Pt, Trace } from './types'
import { Rec } from './types'

const isAlgo = (v: unknown): v is Algo => !!v && typeof v === 'object' && 'run' in (v as object) && 'code' in (v as object)

// Sorted by id inside each file: the order of a module's exports differs between the dev server and the built site.
export const ALGOS: Algo[] = [fnd, bas, cpt, reg, cls, ens, bst, uns, evl, mor, adv].flatMap(m => Object.values(m).filter(isAlgo).sort((a, b) => (a.id < b.id ? -1 : 1)))
/** The same list in the order of the lessons, for menus. */
export const IN_ORDER = ALGOS.slice().sort((a, b) => (a.topics[0] < b.topics[0] ? -1 : a.topics[0] > b.topics[0] ? 1 : 0))
export const ALGO_BY_ID: Record<string, Algo> = Object.fromEntries(ALGOS.map(a => [a.id, a]))

/** The first choice where two visualizers list a topic at the same position. tests/content.test.ts finds missing ones. */
const PRIMARY: Record<string, string> = {
  M001: 'venn', M007: 'valueiter', M012: 'biasvar', M049: 'forestreg', M053: 'lgbm', M060: 'silhouette', M070: 'split', M074: 'shapley', M075: 'tracking', M078: 'cdrift', M084: 'conformal',
}
/** Which algorithms visualise a topic code (first is the primary one). */
export function algosForTopic(code: string): Algo[] {
  const rank = (a: Algo) => a.topics.indexOf(code) - (PRIMARY[code] === a.id ? 0.5 : 0)
  return ALGOS.filter(a => a.topics.includes(code)).sort((a, b) => rank(a) - rank(b))
}

export function defaultParams(a: Algo): Params {
  return Object.fromEntries(a.params.map(p => [p.key, p.default]))
}

const tidy = (v: number) => +v.toPrecision(12)
/** Slider step giving 50 to 500 stops over a span: a power of ten. */
const niceStep = (span: number) => 10 ** Math.floor(Math.log10(span / 50))

/**
 * Settings for this data. Sliders marked `fit` cover the default examples; when your data lives on another
 * scale (exam marks, prices), their range moves with it, so eps or a query point stays usable.
 */
export function specsFor(a: Algo, data: AnyData | undefined): ParamSpec[] {
  if (!a.params.some(s => s.type === 'range' && s.fit) || !Array.isArray(data) || !data.length) return a.params
  const pts = data as Pt[], e = extent(pts, 0)
  const diag = Math.hypot(e.x[1] - e.x[0], e.y[1] - e.y[0])
  return a.params.map(s => {
    if (s.type !== 'range' || !s.fit) return s
    if (s.fit === 'index') return { ...s, max: pts.length - 1 }
    if (s.fit === 'radius') {
      if (diag < 1e-9 || (diag >= 3 && diag <= 20)) return s
      const step = niceStep((s.max * diag) / 7), at = (v: number) => tidy(Math.max(1, Math.round((v * diag) / 7 / step)) * step)
      return { ...s, min: at(s.min), max: at(s.max), default: at(s.default), step: tidy(step) }
    }
    const [lo, hi] = e[s.fit], span = hi - lo
    if (span < 1e-9 || (lo >= s.min && hi <= s.max && span > 1)) return s
    const step = niceStep(span), at = (v: number) => tidy(Math.round(v / step) * step)
    return { ...s, min: at(lo - span * 0.1), max: at(hi + span * 0.1), default: at((lo + hi) / 2), step: tidy(step) }
  })
}

/** Clamp numbers into range and fall back to defaults so bad input can never crash a run. */
export function sanitizeParams(a: Algo, p: Params, data?: AnyData): Params {
  const out: Params = {}
  const specs = specsFor(a, data)
  for (const [k, s] of specs.entries()) {
    const v = p[s.key]
    if (s.type === 'range') {
      const n = Number(v)
      const moved = s !== a.params[k] && (n < s.min || n > s.max) // value chosen for data on another scale
      out[s.key] = Number.isFinite(n) && !moved ? Math.min(s.max, Math.max(s.min, n)) : s.default
    } else if (s.type === 'select') {
      out[s.key] = s.options.some(o => o.value === v) ? (v as string) : s.default
    } else out[s.key] = typeof v === 'string' ? v.slice(0, 400) : s.default
  }
  return out
}

/** Round drawing coordinates so traces stay small (they cross the worker boundary every run). */
function compact(v: unknown): unknown {
  if (typeof v === 'number') {
    if (Number.isInteger(v)) return v
    const a = Math.abs(v), f = a >= 100 ? 100 : a >= 1 ? 1e4 : 1e6
    return Math.round(v * f) / f
  }
  if (Array.isArray(v)) { for (let i = 0; i < v.length; i++) v[i] = compact(v[i]); return v }
  if (v && typeof v === 'object') { const o = v as Record<string, unknown>; for (const k in o) o[k] = compact(o[k]); return o }
  return v
}
const shared = new WeakSet<object>()
function compactFrames(frames: Frame[]) {
  for (const f of frames) for (const p of f.panels) { if (!shared.has(p)) { compact(p); shared.add(p) } }
}

/** "1 point(s)" → "1 point", "3 support vector(s)" → "3 support vectors". */
export const plural = (s: string) => s.replace(/\b(\d+)((?: [\w-]+)*? [\w-]+)\(s\)/g, (_, n: string, w: string) => `${n}${w}${n === '1' ? '' : 's'}`)

export function runAlgo(id: string, data: AnyData | undefined, params: Params, record = true, seed = 7): Trace {
  const a = ALGO_BY_ID[id]
  if (!a) throw new Error(`Unknown algorithm "${id}"`)
  const d = data ?? a.presets[0]?.make(seed) ?? null
  const rec = new Rec(record)
  const t0 = performance.now()
  const res = a.run(d, sanitizeParams(a, params, d), rec)
  const ms = performance.now() - t0
  if (record) compactFrames(rec.frames)
  for (const f of rec.frames) { f.note = plural(f.note); if (f.row) f.row = f.row.map(v => (typeof v === 'string' ? plural(v) : v)) }
  return { ...res, headline: plural(res.headline), algoId: id, code: a.code, frames: rec.frames, truncated: rec.truncated, ms }
}

/** Time the un-recorded algorithm at each benchmark size (median of 3 runs). */
export function benchAlgo(id: string, params: Params, onPoint: (n: number, ms: number) => void, budgetMs = 4000) {
  const a = ALGO_BY_ID[id]
  if (!a) return
  const start = performance.now()
  for (const n of a.complexity.sizes) {
    const data = a.complexity.gen(n, 1)
    const input = data ?? a.presets[0]?.make(1), p = sanitizeParams(a, params, input)
    const times: number[] = []
    for (let k = 0; k < 3; k++) {
      const rec = new Rec(false)
      const t0 = performance.now()
      a.run(input, p, rec)
      times.push(performance.now() - t0)
    }
    times.sort((x, y) => x - y)
    onPoint(n, times[1])
    if (performance.now() - start > budgetMs) break
  }
}
