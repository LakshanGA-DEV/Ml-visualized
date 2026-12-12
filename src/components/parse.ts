// Parsers for user-supplied data. Each returns either data or a plain-language error.
import type { GridData, Pt, TableData } from '../engine/types'

export type Parsed<T> = { ok: true; data: T; note?: string } | { ok: false; error: string }

const LIMIT = { points: 400, values: 600, rows: 60, baskets: 200 }
const num = (s: string) => (s.trim() === '' ? NaN : Number(s.trim()))
const lines = (txt: string) => txt.split(/\r?\n/).map(l => l.trim()).filter(l => l && !l.startsWith('#'))
const cells = (l: string) => l.split(/[,;\t]/)

export function parsePoints(txt: string, needLabel: boolean): Parsed<Pt[]> {
  const ls = lines(txt)
  if (ls.length && cells(ls[0]).some(c => c.trim() !== '' && !Number.isFinite(num(c)))) ls.shift() // header
  const pts: Pt[] = []
  for (const [k, l] of ls.entries()) {
    const c = cells(l).map(num)
    if (c.length < 2 || !Number.isFinite(c[0]) || !Number.isFinite(c[1])) return { ok: false, error: `Line ${k + 1} needs two numbers, like "1.5, 2.0"${needLabel ? ', 1' : ''}.` }
    if (needLabel && (!Number.isInteger(c[2]) || c[2] < 0 || c[2] > 4)) return { ok: false, error: `Line ${k + 1} needs a class label 0–4 in the third column.` }
    pts.push({ x: c[0], y: c[1], label: needLabel ? c[2] : undefined })
  }
  if (pts.length < 4) return { ok: false, error: 'Add at least 4 points.' }
  if (pts.length > LIMIT.points) return { ok: false, error: `Use at most ${LIMIT.points} points so playback stays smooth.` }
  if (needLabel && new Set(pts.map(p => p.label)).size < 2) return { ok: false, error: 'Use at least two different class labels.' }
  return { ok: true, data: pts }
}

export function parseValues(txt: string): Parsed<number[]> {
  const v = txt.split(/[\s,;]+/).filter(Boolean).map(Number)
  if (v.some(x => !Number.isFinite(x))) return { ok: false, error: 'Only numbers, separated by commas, spaces or new lines.' }
  if (v.length < 8) return { ok: false, error: 'Add at least 8 numbers.' }
  if (v.length > LIMIT.values) return { ok: false, error: `Use at most ${LIMIT.values} numbers.` }
  return { ok: true, data: v }
}

export function parseTable(txt: string): Parsed<TableData> {
  const ls = lines(txt)
  if (ls.length < 3) return { ok: false, error: 'Add a header line and at least 2 rows.' }
  const columns = cells(ls[0]).map(c => c.trim()).filter(Boolean)
  if (columns.length < 1 || columns.length > 8) return { ok: false, error: 'Use 1 to 8 columns.' }
  const rows: (number | null)[][] = []
  for (const [k, l] of ls.slice(1).entries()) {
    const c = cells(l)
    const row = columns.map((_, j) => { const s = (c[j] ?? '').trim(); return s === '' || /^(nan|na|null|\?)$/i.test(s) ? null : Number(s) })
    if (row.some(v => v !== null && !Number.isFinite(v))) return { ok: false, error: `Row ${k + 1}: use numbers, or leave a cell empty for missing.` }
    rows.push(row)
  }
  if (rows.length > LIMIT.rows) return { ok: false, error: `Use at most ${LIMIT.rows} rows.` }
  columns.forEach((_, j) => { if (!rows.some(r => r[j] !== null)) rows[0][j] = 0 })
  return { ok: true, data: { columns, rows } }
}

export function parseBaskets(txt: string): Parsed<string[][]> {
  const b = lines(txt).map(l => Array.from(new Set(cells(l).map(s => s.trim().toLowerCase()).filter(Boolean))))
  if (b.length < 4) return { ok: false, error: 'Add at least 4 baskets, one per line.' }
  if (b.length > LIMIT.baskets) return { ok: false, error: `Use at most ${LIMIT.baskets} baskets.` }
  if (new Set(b.flat()).size > 25) return { ok: false, error: 'Use at most 25 different items.' }
  return { ok: true, data: b }
}

export function parseRatings(txt: string): Parsed<(number | null)[][]> {
  const R = lines(txt).map(l => cells(l).map(s => { const t = s.trim(); return t === '' || t === '?' ? null : Number(t) }))
  if (R.length < 2 || R[0].length < 2) return { ok: false, error: 'Add at least 2 users (rows) and 2 items (columns).' }
  const w = R[0].length
  if (R.some(r => r.length !== w)) return { ok: false, error: 'Every row needs the same number of items. Leave unknown ratings empty or use ?.' }
  if (R.flat().some(v => v !== null && (!Number.isFinite(v) || v < 1 || v > 5))) return { ok: false, error: 'Ratings must be numbers from 1 to 5.' }
  if (R.length > 20 || w > 20) return { ok: false, error: 'Use at most 20 users and 20 items.' }
  if (R.flat().filter(v => v !== null).length < 4) return { ok: false, error: 'Add at least 4 known ratings.' }
  return { ok: true, data: R }
}

export const toCSV = {
  points: (p: Pt[], label: boolean) => ['x,y' + (label ? ',label' : ''), ...p.map(q => `${q.x},${q.y}${label ? `,${q.label ?? 0}` : ''}`)].join('\n'),
  values: (v: number[]) => v.join(', '),
  table: (t: TableData) => [t.columns.join(','), ...t.rows.map(r => r.map(v => (v === null ? '' : v)).join(','))].join('\n'),
  baskets: (b: string[][]) => b.map(x => x.join(', ')).join('\n'),
  ratings: (R: (number | null)[][]) => R.map(r => r.map(v => (v === null ? '' : v)).join(',')).join('\n'),
}

export function validGrid(g: GridData): string | null {
  const inside = ([r, c]: [number, number]) => r >= 0 && c >= 0 && r < g.rows && c < g.cols
  if (!inside(g.goal) || !inside(g.start)) return 'Place one goal and one start inside the grid.'
  if (g.goal[0] === g.start[0] && g.goal[1] === g.start[1]) return 'Start and goal must be different cells.'
  return null
}

/** Problem Lab: guess the task from the shape of the numbers. */
export function detectTask(txt: string): { kind: 'labeled' | 'points' | 'values'; data: Pt[] | number[] } | { error: string } {
  const ls = lines(txt)
  if (!ls.length) return { error: 'Paste some data first.' }
  const first = cells(ls[0])
  const header = first.some(c => c.trim() !== '' && !Number.isFinite(num(c)))
  const body = header ? ls.slice(1) : ls
  const width = body.length ? cells(body[0]).length : 0
  if (width <= 1) { const v = parseValues(body.join(',')); return v.ok ? { kind: 'values', data: v.data } : { error: v.error } }
  const thirdInts = width >= 3 && body.every(l => { const v = num(cells(l)[2] ?? ''); return Number.isInteger(v) && v >= 0 && v <= 4 })
  const p = parsePoints(body.join('\n'), thirdInts)
  if (!p.ok) return { error: p.error }
  return { kind: thirdInts ? 'labeled' : 'points', data: p.data }
}
