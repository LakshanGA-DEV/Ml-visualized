// Every dataset the Datasets and Experiments pages can use, in one shape: rows of numbers plus a target.
import { blobs, linearish, moons, rings, twoClassOverlap, wave, xor } from '../engine/datasets'
import type { Task } from '../engine/experiments'
import { rng } from '../engine/math'
import type { Pt } from '../engine/types'

export interface Dataset { id: string; name: string; task: Task; columns: string[]; target: string; classes: string[] | null; X: number[][]; y: number[]; about: string; source: string }
export interface UserTable { name: string; columns: string[]; rows: string[][]; target: string }
type Card = { id: string; name: string; group: 'Real data' | 'Made for learning'; task: Task; size: string; load: () => Promise<Dataset> }

const points = (id: string, name: string, about: string, make: () => Pt[], classes: string[] | null): Card => {
  const load = async (): Promise<Dataset> => { const p = make(); return classes ? { id, name, task: 'classify', columns: ['x', 'y'], target: 'class', classes, X: p.map(q => [q.x, q.y]), y: p.map(q => q.label ?? 0), about, source: 'Generated in the app with a fixed seed' } : { id, name, task: 'regress', columns: ['x'], target: 'y', classes: null, X: p.map(q => [q.x]), y: p.map(q => q.y), about, source: 'Generated in the app with a fixed seed' } }
  return { id, name, group: 'Made for learning', task: classes ? 'classify' : 'regress', size: `${make().length} rows, ${classes ? 2 : 1} feature${classes ? 's' : ''}`, load }
}
const real = (id: string, name: string, task: Task, size: string, get: () => Promise<{ default: unknown }>): Card => ({ id, name, group: 'Real data', task, size, load: async () => (await get()).default as Dataset })

export const DATASETS: Card[] = [
  real('iris', 'Iris flowers', 'classify', '150 rows, 4 features', () => import('./data/iris.json')),
  real('wine', 'Wine chemistry', 'classify', '178 rows, 13 features', () => import('./data/wine.json')),
  real('cancer', 'Breast tumours', 'classify', '569 rows, 10 features', () => import('./data/cancer.json')),
  real('diabetes', 'Diabetes progression', 'regress', '442 rows, 10 features', () => import('./data/diabetes.json')),
  points('moons', 'Two moons', 'Two curved groups that no straight line can separate.', () => moons(200, 4, 0.18), ['upper', 'lower']),
  points('overlap', 'Overlapping classes', 'Two clouds that mix in the middle, so some mistakes are unavoidable.', () => twoClassOverlap(200, 5, 1.4), ['class 0', 'class 1']),
  points('blobs', 'Three blobs', 'Three round groups. Almost every model does well here.', () => blobs(180, 3, 2, 1), ['class 0', 'class 1', 'class 2']),
  points('rings', 'Rings', 'One class surrounds the other.', () => rings(200, 3), ['inner', 'outer']),
  points('xor', 'XOR', 'The class depends on both features together, never on one alone.', () => xor(200, 6), ['class 0', 'class 1']),
  points('noise', 'Pure noise', 'Labels are coin flips. An honest score is about 50%.', () => { const g = rng(12); return Array.from({ length: 200 }, () => ({ x: +(g.normal() * 1.5).toFixed(2), y: +(g.normal() * 1.5).toFixed(2), label: g.next() < 0.5 ? 0 : 1 })) }, ['heads', 'tails']),
  points('line', 'Noisy line', 'A straight relationship with random noise.', () => linearish(120, 4, 1.4, 1, 1.2), null),
  points('outliers', 'Line with outliers', 'A straight line where a few rows are badly wrong.', () => linearish(120, 6, 1.4, 1, 0.9, 8), null),
  points('wave', 'Noisy wave', 'A curve that a straight line cannot follow.', () => wave(150, 5, 0.4), null),
]

// ---------------------------------------------------------------- your own table
const LIMIT = { rows: 1500, cols: 20 }
function splitRow(l: string, sep: string): string[] {
  const out: string[] = []
  let cur = '', q = false
  for (let i = 0; i < l.length; i++) { const c = l[i]; if (c === '"') { if (q && l[i + 1] === '"') { cur += '"'; i++ } else q = !q } else if (c === sep && !q) { out.push(cur.trim()); cur = '' } else cur += c }
  out.push(cur.trim())
  return out
}
const isNum = (s: string) => s !== '' && Number.isFinite(Number(s))
const isGap = (s: string) => /^(nan|na|n\/a|null|\?|)$/i.test(s)
/** Read any CSV with a header line. The last column starts out as the target. */
export function readTable(text: string, name: string): { ok: true; table: UserTable; note: string } | { ok: false; error: string } {
  const ls = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter(l => l.trim())
  if (ls.length < 11) return { ok: false, error: 'Add a header line and at least 10 rows.' }
  const sep = [',', ';', '\t'].reduce((a, b) => (ls[0].split(b).length > ls[0].split(a).length ? b : a)), head = splitRow(ls[0], sep)
  if (head.length < 2) return { ok: false, error: 'The table needs at least two columns: one feature and the target.' }
  if (head.length > LIMIT.cols) return { ok: false, error: `Use at most ${LIMIT.cols} columns.` }
  if (head.every(isNum)) return { ok: false, error: 'The first line should hold the column names, for example "hours,attendance,passed".' }
  const columns = head.map((h, i) => h || `column ${i + 1}`)
  if (new Set(columns).size !== columns.length) return { ok: false, error: 'Two columns have the same name. Rename one of them.' }
  const rows = ls.slice(1, LIMIT.rows + 1).map(l => splitRow(l, sep)), bad = rows.findIndex(r => r.length !== head.length)
  if (bad >= 0) return { ok: false, error: `Row ${bad + 2} has ${rows[bad].length} cells, but the header has ${head.length}.` }
  return { ok: true, table: { name, columns, rows, target: columns[columns.length - 1] }, note: ls.length - 1 > LIMIT.rows ? `Only the first ${LIMIT.rows} rows are used.` : '' }
}
/** Turn the table into numbers: text features are dropped, rows with gaps are skipped, and the target decides the task. */
export function tableDataset(t: UserTable): { data: Dataset; notes: string[] } | { error: string } {
  const at = t.columns.indexOf(t.target), notes: string[] = []
  const numeric = t.columns.filter((_, j) => j !== at && t.rows.some(r => isNum(r[j])) && t.rows.every(r => isNum(r[j]) || isGap(r[j]))), text = t.columns.filter((c, j) => j !== at && !numeric.includes(c))
  if (!numeric.length) return { error: 'No numeric feature columns found. Encode text columns as numbers first (lesson M018).' }
  if (text.length) notes.push(`Skipped text columns: ${text.join(', ')}.`)
  const cols = numeric.map(c => t.columns.indexOf(c)), rows = t.rows.filter(r => !isGap(r[at]) && cols.every(j => isNum(r[j])))
  if (rows.length < t.rows.length) notes.push(`Skipped ${t.rows.length - rows.length} ${t.rows.length - rows.length === 1 ? 'row' : 'rows'} with missing values.`)
  if (rows.length < 10) return { error: 'Fewer than 10 complete rows are left.' }
  const raw = rows.map(r => r[at]), vals = Array.from(new Set(raw)), nums = raw.every(isNum), whole = nums && raw.every(v => Number.isInteger(Number(v)))
  const classify = !nums || (whole && vals.length <= 6), X = rows.map(r => cols.map(j => Number(r[j]))), base = { id: 'mine', name: t.name, columns: numeric, target: t.target, X, about: 'Your own table. It stays in this browser.', source: 'You' }
  if (!classify) return { data: { ...base, task: 'regress', classes: null, y: raw.map(Number) }, notes }
  if (vals.length < 2) return { error: `The target "${t.target}" has only one value, so there is nothing to predict.` }
  if (vals.length > 10) return { error: `The target "${t.target}" has ${vals.length} different text values. Use at most 10 classes.` }
  const classes = nums ? vals.sort((a, b) => Number(a) - Number(b)) : vals.sort()
  return { data: { ...base, task: 'classify', classes, y: raw.map(v => classes.indexOf(v)) }, notes }
}

/** Two columns (and the class) as points for a visualizer, thinned evenly to keep playback smooth. */
export function toPoints(d: Dataset, a: number, b: number, limit = 300): Pt[] {
  const P: Pt[] = d.task === 'classify' ? d.X.map((x, i) => ({ x: x[a], y: x[b], label: d.y[i] })) : d.X.map((x, i) => ({ x: x[a], y: d.y[i] }))
  if (P.length <= limit) return P
  const idx = rng(1).shuffle(P.map((_, i) => i)), out: number[] = []
  if (d.task === 'classify') for (const c of new Set(d.y)) { const m = idx.filter(i => d.y[i] === c); out.push(...m.slice(0, Math.max(2, Math.round((m.length * limit) / P.length)))) } else out.push(...idx.slice(0, limit))
  return out.sort((x, y) => x - y).map(i => P[i])
}
