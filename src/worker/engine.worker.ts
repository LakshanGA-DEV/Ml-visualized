/// <reference lib="webworker" />
// Runs every algorithm off the main thread so the UI never freezes.
import { benchAlgo, runAlgo } from '../engine/registry'
import type { AnyData, Params } from '../engine/types'

export type WorkerRequest =
  | { type: 'run'; reqId: number; algoId: string; data?: AnyData; params: Params; seed?: number }
  | { type: 'bench'; reqId: number; algoId: string; params: Params }

const post = (m: unknown) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m)

self.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data
  try {
    if (msg.type === 'run') {
      const trace = runAlgo(msg.algoId, msg.data, msg.params, true, msg.seed)
      post({ type: 'trace', reqId: msg.reqId, trace })
    } else {
      benchAlgo(msg.algoId, msg.params, (n, ms) => post({ type: 'bench-point', reqId: msg.reqId, n, ms }))
      post({ type: 'bench-done', reqId: msg.reqId })
    }
  } catch (err) {
    post({ type: 'error', reqId: msg.reqId, message: err instanceof Error ? err.message : String(err) })
  }
}
