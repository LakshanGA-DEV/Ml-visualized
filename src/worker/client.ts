// Promise wrapper around the engine worker with a hard timeout.
// If a run hangs (bad params, huge input) the worker is killed and replaced.
import type { AnyData, Params, Trace } from '../engine/types'

type Pending = { resolve: (v: any) => void; reject: (e: Error) => void; onPoint?: (n: number, ms: number) => void; timer: number }

const RUN_TIMEOUT = 8000
const BENCH_TIMEOUT = 15000

class EngineClient {
  private worker: Worker | null = null
  private pending = new Map<number, Pending>()
  private next = 1

  private get w(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('./engine.worker.ts', import.meta.url), { type: 'module' })
      this.worker.onmessage = ev => {
        const m = ev.data
        const p = this.pending.get(m.reqId)
        if (!p) return
        if (m.type === 'bench-point') { p.onPoint?.(m.n, m.ms); return }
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

  private send<T>(payload: object, timeout: number, onPoint?: (n: number, ms: number) => void): Promise<T> {
    const reqId = this.next++
    return new Promise<T>((resolve, reject) => {
      const timer = window.setTimeout(() => this.reset(new Error(`Stopped after ${timeout / 1000}s so the page stays responsive. Try fewer points, epochs or iterations.`)), timeout)
      this.pending.set(reqId, { resolve, reject, onPoint, timer })
      this.w.postMessage({ ...payload, reqId })
    })
  }

  run(algoId: string, data: AnyData | undefined, params: Params, seed?: number): Promise<Trace> {
    return this.send<Trace>({ type: 'run', algoId, data, params, seed }, RUN_TIMEOUT)
  }

  bench(algoId: string, params: Params, onPoint: (n: number, ms: number) => void): Promise<boolean> {
    return this.send<boolean>({ type: 'bench', algoId, params }, BENCH_TIMEOUT, onPoint)
  }

  /** Abandon everything in flight (used when the user changes inputs quickly). */
  cancelAll() {
    if (this.pending.size) this.reset(new Error('cancelled'))
  }
}

export const engine = new EngineClient()
