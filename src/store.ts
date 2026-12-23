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
  restoreProgress: (p: Record<string, boolean[]>) => void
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
      // merge: a tick from either side is kept, so restoring an old backup never loses newer work
      restoreProgress: p => set(s => ({ progress: { ...s.progress, ...Object.fromEntries(Object.entries(p).map(([c, v]) => [c, v.map((on, i) => on || (s.progress[c]?.[i] ?? false))])) } })),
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

const BACKUP = 'ml-visualized-progress'
export const encodeBackup = (progress: Record<string, boolean[]>) => JSON.stringify({ type: BACKUP, version: 1, progress }, null, 2)
/** Read a backup file; returns null for anything that is not one. Unknown topics and odd values are dropped. */
export function decodeBackup(text: string): Record<string, boolean[]> | null {
  try {
    const v = JSON.parse(text)
    if (v?.type !== BACKUP || !v.progress || typeof v.progress !== 'object') return null
    const ok = Object.entries(v.progress).filter((e): e is [string, boolean[]] => /^M0\d\d$/.test(e[0]) && Array.isArray(e[1]) && e[1].length === CHECKS.length && e[1].every(b => typeof b === 'boolean'))
    return Object.fromEntries(ok)
  } catch { return null }
}
