/// <reference lib="webworker" />
// Runs every algorithm off the main thread so the UI never freezes.
import { runExperiment, type ExpInput } from '../engine/experiments'
import { benchAlgo, runAlgo } from '../engine/registry'
import type { AnyData, Params } from '../engine/types'

export type WorkerRequest =
  | { type: 'run'; reqId: number; algoId: string; data?: AnyData; params: Params; seed?: number }
  | { type: 'bench'; reqId: number; algoId: string; params: Params }
  | { type: 'experiment'; reqId: number; input: ExpInput }

const post = (m: unknown) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m)

self.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data
  try {
    if (msg.type === 'run') {
      const trace = runAlgo(msg.algoId, msg.data, msg.params, true, msg.seed)
      post({ type: 'trace', reqId: msg.reqId, trace })
    } else if (msg.type === 'experiment') {
      runExperiment(msg.input, result => post({ type: 'partial', reqId: msg.reqId, value: result }))
      post({ type: 'experiment-done', reqId: msg.reqId })
    } else {
      benchAlgo(msg.algoId, msg.params, (n, ms) => post({ type: 'partial', reqId: msg.reqId, value: [n, ms] }))
      post({ type: 'bench-done', reqId: msg.reqId })
    }
  } catch (err) {
    post({ type: 'error', reqId: msg.reqId, message: err instanceof Error ? err.message : String(err) })
  }
}
