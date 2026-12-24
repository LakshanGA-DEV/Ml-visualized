// Runs a visualizer with the saved settings and data, and encodes shareable links.
import { useEffect, useMemo, useRef, useState } from 'react'
import { defaultParams, sanitizeParams, specsFor } from './engine/registry'
import type { Algo, AnyData, Params, Trace } from './engine/types'
import { useStore } from './store'
import { engine, Superseded } from './worker/client'

export function useRun(algo: Algo) {
  const saved = useStore(s => s.params[algo.id]), presetId = useStore(s => s.preset[algo.id]), custom = useStore(s => s.custom[algo.id])
  const setParamsStore = useStore(s => s.setParams), setPreset = useStore(s => s.setPreset), setCustom = useStore(s => s.setCustom)
  const [seed, setSeed] = useState(7)
  const preset = algo.presets.find(p => p.id === presetId) ?? algo.presets[0]
  const usingCustom = presetId === 'custom' && custom !== undefined
  const data: AnyData = useMemo(() => (usingCustom ? custom : preset?.make(seed) ?? null), [usingCustom, custom, preset, seed])
  const specs = useMemo(() => specsFor(algo, data), [algo, data])
  const params: Params = useMemo(() => sanitizeParams(algo, saved ?? {}, data), [algo, saved, data])
  const [trace, setTrace] = useState<Trace | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const latest = useRef(0)

  useEffect(() => {
    const id = ++latest.current
    setBusy(true)
    const t = window.setTimeout(() => {
      engine.run(algo.id, data, params, seed)
        .then(tr => { if (id === latest.current) { setTrace(tr); setError(null) } })
        .catch((e: Error) => { if (!(e instanceof Superseded) && id === latest.current) setError(e.message) })
        .finally(() => { if (id === latest.current) setBusy(false) })
    }, 160)
    return () => window.clearTimeout(t)
  }, [algo.id, data, params, seed])

  return {
    algo, params, specs, data, trace: trace?.algoId === algo.id ? trace : null, busy, error, seed, usingCustom, hasCustom: custom !== undefined, presetId: usingCustom ? 'custom' : preset?.id,
    setParam: (k: string, v: number | string) => setParamsStore(algo.id, { ...params, [k]: v }),
    resetParams: () => setParamsStore(algo.id, defaultParams(algo)),
    choosePreset: (id: string) => setPreset(algo.id, id),
    newSample: () => setSeed(s => s + 1),
    setSeed,
    applyCustom: (d: AnyData) => setCustom(algo.id, d),
    clearCustom: () => setCustom(algo.id, undefined),
  }
}
export type Run = ReturnType<typeof useRun>

export const encodeSettings = (p: Params) => btoa(String.fromCharCode(...new TextEncoder().encode(JSON.stringify(p)))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
export function decodeSettings(s: string): Params | null {
  try {
    const v = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0))))
    return v && typeof v === 'object' && !Array.isArray(v) ? (v as Params) : null
  } catch { return null }
}
/** Links carry the settings plus the example and sample shown; your own data never leaves the browser. */
export const shareUrl = (run: Run) => `${window.location.href.split('#')[0]}#/visualizer/${run.algo.id}?p=${encodeSettings({ ...run.params, ...(run.usingCustom ? {} : { $preset: run.presetId ?? '', $seed: run.seed }) })}`
export function saveFile(name: string, text: string, type = 'text/plain') {
  const url = URL.createObjectURL(new Blob([text], { type }))
  Object.assign(document.createElement('a'), { href: url, download: name }).click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}
