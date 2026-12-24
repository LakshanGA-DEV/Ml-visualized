// Everything the app remembers in this browser: progress, quiz scores, review dates, notes, settings, data and experiments.
import { create } from 'zustand'
import { createJSONStorage, persist } from 'zustand/middleware'
import type { UserTable } from './content/datasets'
import type { AnyData, Params } from './engine/types'

export const CHECKS = ['Explain it in plain words, with a counterexample', 'Work a small maths or code exercise yourself', 'Apply it in a tiny experiment and inspect what breaks', 'Revisit later and explain it without notes'] as const

/** What the app notices by itself. `best` is the best quiz score, `box` the spaced-repetition level, `due` a day like 2026-12-31. */
export interface Study { read?: boolean; watched?: boolean; best?: number; of?: number; box?: number; due?: string }
export interface SavedRun { id: string; at: string; name: string; task: 'classify' | 'regress'; dataset: string; features: string; folds: number; seed: number; rows: { model: string; settings: string; mean: number; std: number }[]; note: string }

interface State {
  progress: Record<string, boolean[]>
  study: Record<string, Study>
  activity: Record<string, number>
  notes: Record<string, string>
  runs: SavedRun[]
  lastVisited: string | null
  lastAlgo: string
  params: Record<string, Params>
  preset: Record<string, string>
  custom: Record<string, AnyData>
  table: UserTable | null
  speed: number
  side: 'code' | 'settings'
  setTable: (t: UserTable | null) => void
  setSpeed: (s: number) => void
  setSide: (s: 'code' | 'settings') => void
  toggleCheck: (code: string, i: number) => void
  markRead: (code: string) => void
  markWatched: (codes: string[]) => void
  finishQuiz: (code: string, score: number, of: number) => void
  setNote: (code: string, text: string) => void
  addRun: (r: SavedRun) => void
  updateRun: (id: string, note: string) => void
  removeRun: (id: string) => void
  restore: (b: Backup) => void
  resetProgress: () => void
  visit: (code: string) => void
  openAlgo: (id: string) => void
  setParams: (algoId: string, p: Params) => void
  setPreset: (algoId: string, id: string) => void
  setCustom: (algoId: string, d: AnyData | undefined) => void
}

// ---------------------------------------------------------------- days
export const dayKey = (d = new Date()) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
export const addDays = (key: string, n: number) => { const [y, m, d] = key.split('-').map(Number); return dayKey(new Date(y, m - 1, d + n)) }
/** Days in a row with some study, counting back from today (or yesterday, so the streak survives until midnight). */
export function streak(activity: Record<string, number>, today = dayKey()): number {
  let d = activity[today] ? today : addDays(today, -1), n = 0
  while (activity[d]) { n++; d = addDays(d, -1) }
  return n
}
/** Days until the next review at each level. A weak quiz sends the topic back to the first level. */
export const REVIEW_GAPS = [1, 3, 7, 21, 60]
export function nextReview(s: Study, score: number, of: number, today = dayKey()): Study {
  const good = of > 0 && score / of >= 2 / 3
  // answering again before the review is due improves the score but does not skip a level
  const early = s.due !== undefined && s.due > today
  const box = !good ? 0 : s.box === undefined ? 0 : early ? s.box : Math.min(REVIEW_GAPS.length - 1, s.box + 1)
  return { ...s, best: Math.max(s.best ?? 0, score), of, box, due: good && early ? s.due : addDays(today, REVIEW_GAPS[box]) }
}

// ---------------------------------------------------------------- status of a topic
export type Status = 'new' | 'learning' | 'mastered'
export const quizPassed = (s?: Study) => !!s?.of && (s.best ?? 0) / s.of >= 2 / 3
export function topicProgress(checks: boolean[] | undefined, s: Study | undefined) {
  const auto = [!!s?.read, !!s?.watched, quizPassed(s)], ticks = checks ?? [false, false, false, false]
  const mastered = ticks.every(Boolean), done = [...auto, ...ticks].filter(Boolean).length
  const status: Status = mastered ? 'mastered' : done || s?.of ? 'learning' : 'new'
  return { status, percent: mastered ? 100 : Math.round((100 * done) / 7), auto }
}
export const doneCount = (p: Record<string, boolean[]>) => Object.values(p).filter(v => v.length === CHECKS.length && v.every(Boolean)).length
export const dueCodes = (study: Record<string, Study>, today = dayKey()) => Object.entries(study).filter(([, s]) => s.due && s.due <= today).sort((a, b) => (a[1].due! < b[1].due! ? -1 : 1)).map(([c]) => c)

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

const log = (s: State, n = 1) => ({ activity: { ...s.activity, [dayKey()]: (s.activity[dayKey()] ?? 0) + n } })
const patch = (s: State, code: string, v: Partial<Study>) => ({ study: { ...s.study, [code]: { ...s.study[code], ...v } } })

export const useStore = create<State>()(
  persist(
    set => ({
      progress: {}, study: {}, activity: {}, notes: {}, runs: [],
      lastVisited: null, lastAlgo: 'kmeans', params: {}, preset: {}, custom: {}, table: null, speed: 2, side: 'code',
      setTable: table => set({ table }),
      setSpeed: speed => set({ speed }),
      setSide: side => set({ side }),
      toggleCheck: (code, i) => set(s => {
        const cur = s.progress[code]?.slice() ?? [false, false, false, false]
        cur[i] = !cur[i]
        return { progress: { ...s.progress, [code]: cur }, ...(cur[i] ? log(s) : {}) }
      }),
      markRead: code => set(s => (s.study[code]?.read ? s : { ...patch(s, code, { read: true }), ...log(s) })),
      markWatched: codes => set(s => {
        const fresh = codes.filter(c => !s.study[c]?.watched)
        return fresh.length ? { study: { ...s.study, ...Object.fromEntries(fresh.map(c => [c, { ...s.study[c], watched: true }])) }, ...log(s) } : s
      }),
      finishQuiz: (code, score, of) => set(s => ({ study: { ...s.study, [code]: nextReview(s.study[code] ?? {}, score, of) }, ...log(s, 2) })),
      setNote: (code, text) => set(s => { const notes = { ...s.notes }; if (text.trim()) notes[code] = text.slice(0, 20000); else delete notes[code]; return { notes } }),
      addRun: r => set(s => ({ runs: [r, ...s.runs].slice(0, 60), ...log(s) })),
      updateRun: (id, note) => set(s => ({ runs: s.runs.map(r => (r.id === id ? { ...r, note: note.slice(0, 500) } : r)) })),
      removeRun: id => set(s => ({ runs: s.runs.filter(r => r.id !== id) })),
      // merge: work from either side is kept, so restoring an old backup never loses newer progress
      restore: b => set(s => ({
        progress: { ...s.progress, ...Object.fromEntries(Object.entries(b.progress).map(([c, v]) => [c, v.map((on, i) => on || (s.progress[c]?.[i] ?? false))])) },
        study: { ...s.study, ...Object.fromEntries(Object.entries(b.study).map(([c, v]) => { const m = s.study[c] ?? {}; return [c, { read: m.read || v.read, watched: m.watched || v.watched, ...((v.best ?? -1) > (m.best ?? -1) ? { best: v.best, of: v.of } : { best: m.best, of: m.of }), box: Math.max(m.box ?? -1, v.box ?? -1) < 0 ? undefined : Math.max(m.box ?? 0, v.box ?? 0), due: [m.due, v.due].filter(Boolean).sort().at(-1) }] })) },
        activity: { ...s.activity, ...Object.fromEntries(Object.entries(b.activity).map(([d, n]) => [d, Math.max(n, s.activity[d] ?? 0)])) },
        notes: { ...b.notes, ...s.notes },
        runs: [...s.runs, ...b.runs.filter(r => !s.runs.some(q => q.id === r.id))].slice(0, 60),
      })),
      resetProgress: () => set({ progress: {}, study: {}, activity: {}, lastVisited: null }),
      visit: code => set({ lastVisited: code }),
      openAlgo: lastAlgo => set({ lastAlgo }),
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
    // version 1 stored the same `progress`, `params`, `preset` and `custom`, so old saves load unchanged
    { name: 'ml-visualized', storage: safeStorage, version: 2, migrate: old => old as State },
  ),
)

// ---------------------------------------------------------------- backup
export interface Backup { progress: Record<string, boolean[]>; study: Record<string, Study>; activity: Record<string, number>; notes: Record<string, string>; runs: SavedRun[] }
const BACKUP = 'ml-visualized-progress'
export const encodeBackup = ({ progress, study, activity, notes, runs }: Backup) => JSON.stringify({ type: BACKUP, version: 2, progress, study, activity, notes, runs }, null, 2)
const isCode = (c: string) => /^M0(?!00)([0-7]\d|8[0-5])$/.test(c)
const isDay = (d: unknown): d is string => typeof d === 'string' && /^\d{4}-\d\d-\d\d$/.test(d)
const obj = (v: unknown): [string, unknown][] => (v && typeof v === 'object' && !Array.isArray(v) ? Object.entries(v) : [])
/** Read a backup file; returns null for anything that is not one. Unknown topics and odd values are dropped. */
export function decodeBackup(text: string): Backup | null {
  try {
    const v = JSON.parse(text)
    if (v?.type !== BACKUP || !v.progress || typeof v.progress !== 'object') return null
    const int = (n: unknown, hi: number) => (Number.isInteger(n) && (n as number) >= 0 && (n as number) <= hi ? (n as number) : undefined)
    return {
      progress: Object.fromEntries(obj(v.progress).filter((e): e is [string, boolean[]] => isCode(e[0]) && Array.isArray(e[1]) && e[1].length === CHECKS.length && e[1].every(b => typeof b === 'boolean'))),
      study: Object.fromEntries(obj(v.study).filter(([c]) => isCode(c)).map(([c, x]) => { const s = (x ?? {}) as Record<string, unknown>; return [c, { read: s.read === true || undefined, watched: s.watched === true || undefined, best: int(s.best, 50), of: int(s.of, 50), box: int(s.box, REVIEW_GAPS.length - 1), due: isDay(s.due) ? s.due : undefined }] })),
      activity: Object.fromEntries(obj(v.activity).filter((e): e is [string, number] => isDay(e[0]) && int(e[1], 1e5) !== undefined)),
      notes: Object.fromEntries(obj(v.notes).filter((e): e is [string, string] => isCode(e[0]) && typeof e[1] === 'string')),
      runs: Array.isArray(v.runs) ? v.runs.filter((r: SavedRun) => r && typeof r.id === 'string' && typeof r.dataset === 'string' && typeof r.name === 'string' && Array.isArray(r.rows) && r.rows.every(q => typeof q?.model === 'string' && typeof q?.settings === 'string' && Number.isFinite(q?.mean) && Number.isFinite(q?.std))).slice(0, 60) : [],
    }
  } catch { return null }
}
