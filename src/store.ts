// Persistent per-user state: progress on the board, last square, saved params and custom data.
import { create } from 'zustand'
import { createJSONStorage, persist } from 'zustand/middleware'
import type { AnyData, Params } from './engine/types'

export const CHECKS = ['Explain it in plain words, with a counterexample', 'Work a small maths or code exercise yourself', 'Apply it in a tiny experiment and inspect what breaks', 'Revisit later and explain it without notes'] as const

interface State {
  progress: Record<string, boolean[]>
  lastVisited: string | null
  params: Record<string, Params>
  preset: Record<string, string>
  custom: Record<string, AnyData>
  speed: number
  setSpeed: (s: number) => void
  toggleCheck: (code: string, i: number) => void
  visit: (code: string) => void
  setParams: (algoId: string, p: Params) => void
  setPreset: (algoId: string, id: string) => void
  setCustom: (algoId: string, d: AnyData | undefined) => void
}

// localStorage can throw (private mode, quota); fall back to memory so the app still works.
const safeStorage = createJSONStorage(() => {
  try {
    const k = '__mlv_probe__'
    localStorage.setItem(k, '1'); localStorage.removeItem(k)
    return localStorage
  } catch {
    const mem = new Map<string, string>()
    return { getItem: (k: string) => mem.get(k) ?? null, setItem: (k: string, v: string) => void mem.set(k, v), removeItem: (k: string) => void mem.delete(k) }
  }
})

export const useStore = create<State>()(
  persist(
    set => ({
      progress: {},
      lastVisited: null,
      params: {},
      preset: {},
      custom: {},
      speed: 4,
      setSpeed: speed => set({ speed }),
      toggleCheck: (code, i) => set(s => {
        const cur = s.progress[code]?.slice() ?? [false, false, false, false]
        cur[i] = !cur[i]
        return { progress: { ...s.progress, [code]: cur } }
      }),
      visit: code => set({ lastVisited: code }),
      setParams: (algoId, p) => set(s => ({ params: { ...s.params, [algoId]: p } })),
      // switching to a preset keeps your data, so you can come back to it from the Data menu
      setPreset: (algoId, id) => set(s => ({ preset: { ...s.preset, [algoId]: id } })),
      setCustom: (algoId, d) => set(s => {
        const custom = { ...s.custom }
        if (d === undefined) delete custom[algoId]
        else custom[algoId] = d
        return { custom, preset: { ...s.preset, [algoId]: d === undefined ? '' : 'custom' } }
      }),
    }),
    { name: 'ml-visualized', storage: safeStorage, version: 1 },
  ),
)

export const doneCount = (p: Record<string, boolean[]>) => Object.values(p).filter(v => v.every(Boolean)).length
