// Turns a topic into the short run its panel plays: which visualizer, on what data, and which of its steps.
import { TOUR_BY_CODE, type Tour } from '../content/showcase'
import { ALGO_BY_ID, algosForTopic, defaultParams } from '../engine/registry'
import type { Algo, AnyData, Frame, Panel, Params, Trace } from '../engine/types'
import { stickyPanels } from '../player/Player'
import { engine } from '../worker/client'

/** Same example for every visitor, whatever they saved in the Visualizer. */
export const SEED = 7
/** Shorter runs are played whole. Longer ones keep at least this many steps. */
export const FILL = 24

export interface Plan { tour: Tour; algo: Algo; preset: string; params: Params; others: Algo[] }
export function planFor(code: string): Plan {
  const tour = TOUR_BY_CODE[code], all = algosForTopic(code), algo = tour.algo ? ALGO_BY_ID[tour.algo] : all[0]
  return { tour, algo, preset: tour.preset ?? algo.presets[0].id, params: { ...defaultParams(algo), ...tour.params }, others: all.filter(a => a !== algo) }
}
export const dataFor = ({ algo, preset }: Plan): AnyData => algo.presets.find(p => p.id === preset)?.make(SEED) ?? null

/** Positions of `n` evenly spaced items, always with the first and the last. */
export function spread(total: number, n: number): number[] {
  if (total <= n) return Array.from({ length: total }, (_, i) => i)
  return Array.from({ length: n }, (_, k) => Math.round((k * (total - 1)) / (n - 1)))
}
/** The numbers of a step that also appear in the final result, such as the accuracy or the number of clusters. */
export function resultOf(f: Frame, trace: Pick<Trace, 'metrics'>) {
  const keys = new Set(Object.keys(trace.metrics ?? {}).map(k => k.toLowerCase()))
  return JSON.stringify(Object.entries(f.vars ?? {}).filter(([k]) => keys.has(k.toLowerCase())))
}
/**
 * Steps worth playing: the first, the last, every step where the code line or a result changes, and evenly
 * spaced ones in between until there are at least FILL (or all of them).
 */
export function sampleSteps(frames: Frame[], trace: Pick<Trace, 'metrics'>, fill = FILL): number[] {
  const n = frames.length, keep = new Set([0, n - 1])
  if (n <= fill) return frames.map((_, i) => i)
  for (let i = 1; i < n; i++) if (frames[i].line !== frames[i - 1].line || resultOf(frames[i], trace) !== resultOf(frames[i - 1], trace)) keep.add(i)
  for (const i of spread(n, Math.max(0, fill))) keep.add(i)
  return [...keep].sort((a, b) => a - b)
}

export interface Segment { code: string[]; headline: string; metrics: Record<string, string | number>; frames: Frame[]; steps: number[]; total: number; partial: boolean }

/** Keep only what the tour shows. Pictures are filled in before sampling, because a step may reuse an earlier one. */
export function toSegment({ tour }: Plan, trace: Trace): Segment {
  const n = trace.frames.length, chosen = tour.steps ? tour.steps.flatMap(([a, b]) => trace.frames.map((_, i) => i).slice(a, b)) : trace.frames.map((_, i) => i)
  if (!chosen.length) throw new Error('The run recorded no steps.')
  const pictures = stickyPanels(trace.frames), want = tour.show ?? [0]
  const heading = (p: Panel, k: number): Panel => (p.title ? { ...p, title: tour.titles?.[k] ?? p.title.replace(/ \(.*\)$/, '') } : p)
  // a step with fewer pictures shows the last one it has, so the panel never goes blank
  const pick = (all: Panel[]) => [...new Set(want.map(k => Math.min(k, all.length - 1)))].flatMap(k => all[k] ?? []).map(heading)
  const steps = sampleSteps(chosen.map(i => trace.frames[i]), trace).map(k => chosen[k])
  return { code: trace.code, headline: trace.headline, metrics: trace.metrics ?? {}, steps, total: n, partial: !!tour.steps, frames: steps.map(i => ({ ...trace.frames[i], panels: pick(pictures[i]) })) }
}

/**
 * Runs for the tours, kept for the session. Holds at most `bound` topics and drops the one that was not used for
 * the longest time. A failed run is not kept, so asking again tries again.
 */
export class SegmentCache {
  private kept = new Map<string, Segment>()
  private running = new Map<string, Promise<Segment>>()
  constructor(private run: (code: string, signal?: AbortSignal) => Promise<Segment>, readonly bound = 24) {}

  get size() { return this.kept.size }
  peek = (code: string) => this.kept.get(code)

  load(code: string, signal?: AbortSignal): Promise<Segment> {
    const hit = this.kept.get(code)
    if (hit) { this.kept.delete(code); this.kept.set(code, hit); return Promise.resolve(hit) } // now the most recent one
    const busy = this.running.get(code)
    if (busy) return busy
    const job = this.run(code, signal).then(s => { this.kept.set(code, s); if (this.kept.size > this.bound) this.kept.delete(this.kept.keys().next().value as string); return s })
    this.running.set(code, job)
    const done = () => { if (this.running.get(code) === job) this.running.delete(code) }
    job.then(done, done)
    signal?.addEventListener('abort', done, { once: true }) // at once, so the next caller does not get the abandoned job
    return job
  }
}
export const segments = new SegmentCache((code, signal) => { const p = planFor(code); return engine.enqueue(p.algo.id, dataFor(p), p.params, SEED, signal).then(t => toSegment(p, t)) })
