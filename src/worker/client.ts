// Promise wrapper around an engine worker, with a hard timeout and "latest wins" scheduling.
// - If a run hangs (huge input, extreme settings) the worker is killed and replaced.
// - While a run is in flight, newer requests replace older queued ones, so dragging a
//   slider never builds up a backlog of stale work.
// - Benchmarks use their own worker so they never delay the visualizer.
import type { ExpInput, ExpResult } from '../engine/experiments'
import type { AnyData, Params, Trace } from '../engine/types'

type Pending = { resolve: (v: any) => void; reject: (e: Error) => void; onPart?: (v: any) => void; timer: number }
type Queued = { payload: object; timeout: number; resolve: (v: any) => void; reject: (e: Error) => void }

export class Superseded extends Error { constructor() { super('superseded') } }

const RUN_TIMEOUT = 8000
const BENCH_TIMEOUT = 15000
const EXPERIMENT_TIMEOUT = 90000

class EngineClient {
  private worker: Worker | null = null
  private pending = new Map<number, Pending>()
  private next = 1
  private queued: Queued | null = null
  private busy = false

  private get w(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('./engine.worker.ts', import.meta.url), { type: 'module' })
      this.worker.onmessage = ev => {
        const m = ev.data
        const p = this.pending.get(m.reqId)
        if (!p) return
        if (m.type === 'partial') { p.onPart?.(m.value); return }
        clearTimeout(p.timer)
        this.pending.delete(m.reqId)
        if (m.type === 'error') p.reject(new Error(m.message))
        else p.resolve(m.type === 'trace' ? m.trace : true)
      }
      this.worker.onerror = ev => this.reset(new Error(ev.message || 'The engine crashed. It has been restarted.'))
    }
    return this.worker
  }

  private reset(err: Error) {
    this.worker?.terminate()
    this.worker = null
    this.pending.forEach(p => { clearTimeout(p.timer); p.reject(err) })
    this.pending.clear()
  }

  private send<T>(payload: object, timeout: number, onPart?: (v: any) => void): Promise<T> {
    const reqId = this.next++
    return new Promise<T>((resolve, reject) => {
      const timer = window.setTimeout(() => this.reset(new Error(`Stopped after ${timeout / 1000}s so the page stays responsive. Try fewer points, trees or iterations.`)), timeout)
      this.pending.set(reqId, { resolve, reject, onPart, timer })
      this.w.postMessage({ ...payload, reqId })
    })
  }

  /** Only the newest request waits; anything it replaces rejects with Superseded. */
  private latest<T>(payload: object, timeout: number): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      if (this.queued) this.queued.reject(new Superseded())
      this.queued = { payload, timeout, resolve, reject }
      this.pump()
    })
  }

  private pump() {
    if (this.busy || !this.queued) return
    const job = this.queued
    this.queued = null
    this.busy = true
    this.send(job.payload, job.timeout)
      .then(job.resolve, job.reject)
      .finally(() => { this.busy = false; this.pump() })
  }

  run(algoId: string, data: AnyData | undefined, params: Params, seed?: number): Promise<Trace> {
    return this.latest<Trace>({ type: 'run', algoId, data, params, seed }, RUN_TIMEOUT)
  }

  bench(algoId: string, params: Params, onPoint: (n: number, ms: number) => void): Promise<boolean> {
    return this.send<boolean>({ type: 'bench', algoId, params }, BENCH_TIMEOUT, ([n, ms]) => onPoint(n, ms))
  }

  experiment(input: ExpInput, onResult: (r: ExpResult) => void): Promise<boolean> {
    return this.send<boolean>({ type: 'experiment', input }, EXPERIMENT_TIMEOUT, onResult)
  }

  cancel() { this.reset(new Error('Stopped.')) }
}

/** Visualizer runs. */
export const engine = new EngineClient()
/** Benchmarks and experiments (separate worker so they never block a run). */
export const benchEngine = new EngineClient()
