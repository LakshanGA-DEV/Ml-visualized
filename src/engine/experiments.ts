// Fair model comparison on any number of features: the same folds, scaling learned inside each fold, a baseline in every table.
import { argmax, lstsq, mean, r2score, range, rng, std } from './math'
import { buildTree, logisticClassifier, predictTree, smo, type TreeNode } from './models'

export type Task = 'classify' | 'regress'
export interface Knob { key: string; label: string; default: number | string; min?: number; max?: number; step?: number; options?: string[] }
export interface ModelSpec { id: string; name: string; task: Task; algo?: string; knobs: Knob[]; scaled: boolean; fit: (X: number[][], y: number[], p: Record<string, number | string>, k: number, seed: number) => (x: number[]) => number }

const num = (key: string, label: string, d: number, min: number, max: number, step = 1): Knob => ({ key, label, default: d, min, max, step })
const d2 = (a: number[], b: number[]) => { let s = 0; for (let j = 0; j < a.length; j++) s += (a[j] - b[j]) ** 2; return s }
const nearest = (X: number[][], x: number[], k: number) => X.map((a, i) => ({ i, d: d2(a, x) })).sort((a, b) => a.d - b.d || a.i - b.i).slice(0, k)
const vote = (c: number[], k: number) => { const v = new Array(k).fill(0); c.forEach(q => v[q]++); return argmax(v) }

function forest(X: number[][], y: number[], p: Record<string, number | string>, seed: number, opts: { criterion: 'gini' | 'mse'; nClasses?: number; maxFeatures: number }): TreeNode[] {
  const g = rng(seed + 1), n = X.length
  return range(+p.trees).map(() => { const idx = range(n).map(() => g.int(n)); return buildTree(idx.map(i => X[i]), idx.map(i => y[i]), { maxDepth: +p.depth, rng: g, ...opts }) })
}
const leaf = (t: TreeNode, x: number[]) => { let c = t; while (c.left && c.right) c = x[c.feat as number] <= (c.thr as number) ? c.left : c.right; return c }

/** Boosted log-odds for one yes/no question. */
function boostBinary(X: number[][], y: number[], p: Record<string, number | string>) {
  const q = Math.min(1 - 1e-6, Math.max(1e-6, mean(y))), F0 = Math.log(q / (1 - q)), F = y.map(() => F0), trees: { t: TreeNode; v: Map<string, number> }[] = []
  for (let m = 0; m < +p.stages; m++) {
    const pr = F.map(f => 1 / (1 + Math.exp(-f))), r = y.map((v, i) => v - pr[i]), t = buildTree(X, r, { maxDepth: +p.depth, criterion: 'mse' }), a = new Map<string, number>(), b = new Map<string, number>(), v = new Map<string, number>(), at = X.map(x => leaf(t, x).id)
    at.forEach((id, i) => { a.set(id, (a.get(id) ?? 0) + r[i]); b.set(id, (b.get(id) ?? 0) + pr[i] * (1 - pr[i])) })
    a.forEach((s, id) => { const d = b.get(id) as number; v.set(id, d < 1e-150 ? 0 : s / d) })
    at.forEach((id, i) => { F[i] += +p.lr * (v.get(id) as number) })
    trees.push({ t, v })
  }
  return (x: number[]) => trees.reduce((s, q2) => s + +p.lr * (q2.v.get(leaf(q2.t, x).id) ?? 0), F0)
}

export const MODELS: ModelSpec[] = [
  { id: 'c-base', name: 'Baseline: most common class', task: 'classify', knobs: [], scaled: false, fit: (_X, y, _p, k) => { const c = vote(y, k); return () => c } },
  { id: 'c-logreg', name: 'Logistic regression', task: 'classify', algo: 'logreg', scaled: true, knobs: [num('C', 'C', 1, 0.01, 100, 0.01)], fit: (X, y, p, k) => logisticClassifier(X, y, k, { C: +p.C }) },
  { id: 'c-knn', name: 'K-nearest neighbours', task: 'classify', algo: 'knn', scaled: true, knobs: [num('k', 'k', 5, 1, 50)], fit: (X, y, p, k) => x => vote(nearest(X, x, +p.k).map(q => y[q.i]), k) },
  { id: 'c-gnb', name: 'Gaussian naive Bayes', task: 'classify', algo: 'gnb', scaled: false, knobs: [], fit: (X, y, _p, k) => {
    const D = range(X[0].length), eps = 1e-9 * Math.max(...D.map(j => std(X.map(x => x[j])) ** 2))
    const S = range(k).map(c => { const R = X.filter((_, i) => y[i] === c); return R.length ? { lp: Math.log(R.length / X.length), m: D.map(j => mean(R.map(r => r[j]))), v: D.map(j => std(R.map(r => r[j])) ** 2 + eps) } : null })
    return x => argmax(S.map(s => (s ? s.lp + D.reduce((a, j) => a - 0.5 * Math.log(2 * Math.PI * s.v[j]) - (x[j] - s.m[j]) ** 2 / (2 * s.v[j]), 0) : -Infinity)))
  } },
  { id: 'c-tree', name: 'Decision tree', task: 'classify', algo: 'dtree', scaled: false, knobs: [num('depth', 'max_depth', 4, 1, 12), num('leaf', 'min_samples_leaf', 1, 1, 30)], fit: (X, y, p, k) => { const t = buildTree(X, y, { maxDepth: +p.depth, minLeaf: +p.leaf, criterion: 'gini', nClasses: k }); return x => predictTree(t, x) } },
  { id: 'c-forest', name: 'Random forest', task: 'classify', algo: 'rforest', scaled: false, knobs: [num('trees', 'trees', 50, 5, 200, 5), num('depth', 'max_depth', 8, 1, 12)], fit: (X, y, p, k, seed) => { const T = forest(X, y, p, seed, { criterion: 'gini', nClasses: k, maxFeatures: Math.max(1, Math.floor(Math.sqrt(X[0].length))) }); return x => vote(T.map(t => predictTree(t, x)), k) } },
  { id: 'c-boost', name: 'Gradient boosting', task: 'classify', algo: 'gbclf', scaled: false, knobs: [num('stages', 'trees', 50, 5, 150, 5), num('lr', 'learning_rate', 0.1, 0.02, 1, 0.02), num('depth', 'max_depth', 2, 1, 5)], fit: (X, y, p, k) => { if (k === 2) { const f = boostBinary(X, y, p); return x => (f(x) >= 0 ? 1 : 0) } const fs = range(k).map(c => boostBinary(X, y.map(v => (v === c ? 1 : 0)), p)); return x => argmax(fs.map(f => f(x))) } },
  { id: 'c-svm', name: 'Support vector machine', task: 'classify', algo: 'svm', scaled: true, knobs: [{ key: 'kernel', label: 'kernel', default: 'rbf', options: ['rbf', 'linear'] }, num('C', 'C', 1, 0.05, 50, 0.05)], fit: (X, y, p, k) => {
    // gamma='scale' for standardised features is 1 / (number of features · variance)
    const flat = X.flat(), gamma = 1 / (X[0].length * (std(flat) ** 2 || 1)), K = (a: number[], b: number[]) => (p.kernel === 'linear' ? a.reduce((s, v, j) => s + v * b[j], 0) : Math.exp(-gamma * d2(a, b)))
    const pairs = range(k).flatMap(a => range(k).filter(b => b > a).map(b => [a, b])).filter(([a, b]) => y.includes(a) && y.includes(b)).map(([a, b]) => { const idx = range(X.length).filter(i => y[i] === a || y[i] === b), Z = idx.map(i => X[i]), t = idx.map(i => (y[i] === a ? 1 : -1)), m = smo(Z.map(u => Z.map(v => K(u, v))), t, +p.C), bias = m.bias(), sv = range(Z.length).filter(i => m.al[i] > 0); return { a, b, f: (x: number[]) => sv.reduce((s, i) => s + m.al[i] * t[i] * K(Z[i], x), bias) } })
    return x => vote(pairs.map(q => (q.f(x) > 0 ? q.a : q.b)), k)
  } },
  { id: 'r-base', name: 'Baseline: predict the mean', task: 'regress', knobs: [], scaled: false, fit: (_X, y) => { const m = mean(y); return () => m } },
  { id: 'r-linear', name: 'Linear regression', task: 'regress', algo: 'ols', scaled: true, knobs: [], fit: (X, y) => { const w = lstsq(X.map(x => [1, ...x]), y); return x => x.reduce((s, v, j) => s + v * w[j + 1], w[0]) } },
  { id: 'r-ridge', name: 'Ridge regression', task: 'regress', algo: 'regpath', scaled: true, knobs: [num('alpha', 'alpha', 1, 0, 500, 0.5)], fit: (X, y, p) => { const w = lstsq(X.map(x => [1, ...x]), y, +p.alpha); return x => x.reduce((s, v, j) => s + v * w[j + 1], w[0]) } },
  { id: 'r-knn', name: 'K-nearest neighbours', task: 'regress', algo: 'knn', scaled: true, knobs: [num('k', 'k', 10, 1, 60)], fit: (X, y, p) => x => mean(nearest(X, x, +p.k).map(q => y[q.i])) },
  { id: 'r-tree', name: 'Decision tree', task: 'regress', algo: 'treereg', scaled: false, knobs: [num('depth', 'max_depth', 3, 1, 12), num('leaf', 'min_samples_leaf', 5, 1, 40)], fit: (X, y, p) => { const t = buildTree(X, y, { maxDepth: +p.depth, minLeaf: +p.leaf, criterion: 'mse' }); return x => predictTree(t, x) } },
  { id: 'r-forest', name: 'Random forest', task: 'regress', algo: 'forestreg', scaled: false, knobs: [num('trees', 'trees', 50, 5, 200, 5), num('depth', 'max_depth', 6, 1, 12)], fit: (X, y, p, _k, seed) => { const T = forest(X, y, p, seed, { criterion: 'mse', maxFeatures: Math.max(1, Math.ceil(X[0].length / 3)) }); return x => mean(T.map(t => predictTree(t, x))) } },
  { id: 'r-boost', name: 'Gradient boosting', task: 'regress', algo: 'gbrt', scaled: false, knobs: [num('stages', 'trees', 60, 5, 200, 5), num('lr', 'learning_rate', 0.1, 0.02, 1, 0.02), num('depth', 'max_depth', 2, 1, 5)], fit: (X, y, p) => { const m = mean(y), F = y.map(() => m), T: TreeNode[] = []; for (let s = 0; s < +p.stages; s++) { const t = buildTree(X, y.map((v, i) => v - F[i]), { maxDepth: +p.depth, criterion: 'mse' }); X.forEach((x, i) => { F[i] += +p.lr * predictTree(t, x) }); T.push(t) } return x => T.reduce((s, t) => s + +p.lr * predictTree(t, x), m) } },
]
export const MODEL_BY_ID = Object.fromEntries(MODELS.map(m => [m.id, m]))
export const knobDefaults = (m: ModelSpec): Record<string, number | string> => Object.fromEntries(m.knobs.map(k => [k.key, k.default]))

export interface ExpInput { task: Task; X: number[][]; y: number[]; k: number; folds: number; seed: number; models: { id: string; params: Record<string, number | string> }[] }
export interface ExpResult { id: string; params: Record<string, number | string>; scores: number[]; mean: number; std: number; train: number; /** macro F1 or RMSE */ second: number; ms: number; confusion?: number[][]; pred: number[]; region?: { nx: number; ny: number; cells: number[] }; curve?: [number, number][] }

/** Shuffled folds; classification keeps the class mix in each fold. */
export function makeFolds(task: Task, y: number[], folds: number, seed: number): number[] {
  const g = rng(seed), n = y.length, out = new Array(n).fill(0)
  const order = task === 'classify' ? Array.from(new Set(y)).sort((a, b) => a - b).flatMap(c => g.shuffle(range(n).filter(i => y[i] === c))) : g.shuffle(range(n))
  order.forEach((i, j) => { out[i] = j % folds })
  return out
}
function train(m: ModelSpec, X: number[][], y: number[], p: Record<string, number | string>, k: number, seed: number) {
  if (!m.scaled) return m.fit(X, y, p, k, seed)
  const D = range(X[0].length), mu = D.map(j => mean(X.map(x => x[j]))), sd = D.map(j => std(X.map(x => x[j])) || 1), z = (x: number[]) => x.map((v, j) => (v - mu[j]) / sd[j]), f = m.fit(X.map(z), y, p, k, seed)
  return (x: number[]) => f(z(x))
}
export function macroF1(y: number[], pred: number[], k: number) {
  const f = range(k).filter(c => y.includes(c) || pred.includes(c)).map(c => { let tp = 0, fp = 0, fn = 0; y.forEach((t, i) => { if (pred[i] === c && t === c) tp++; else if (pred[i] === c) fp++; else if (t === c) fn++ }); return tp ? (2 * tp) / (2 * tp + fp + fn) : 0 })
  return mean(f)
}
export function runExperiment(e: ExpInput, onResult: (r: ExpResult) => void, foldIds = makeFolds(e.task, e.y, e.folds, e.seed)) {
  const { X, y, k, task } = e, n = X.length, score = (t: number[], p: number[]) => (task === 'classify' ? mean(t.map((v, i) => (v === p[i] ? 1 : 0))) : r2score(t, p))
  for (const { id, params } of e.models) {
    const m = MODEL_BY_ID[id], t0 = performance.now(), pred = new Array(n).fill(0), scores: number[] = [], tr: number[] = []
    for (let f = 0; f < e.folds; f++) {
      const a = range(n).filter(i => foldIds[i] !== f), b = range(n).filter(i => foldIds[i] === f), g = train(m, a.map(i => X[i]), a.map(i => y[i]), params, k, e.seed)
      const pb = b.map(i => g(X[i]))
      b.forEach((i, j) => { pred[i] = pb[j] })
      scores.push(score(b.map(i => y[i]), pb)); tr.push(score(a.map(i => y[i]), a.map(i => g(X[i]))))
    }
    const r: ExpResult = { id, params, scores, mean: mean(scores), std: std(scores), train: mean(tr), pred, second: task === 'classify' ? macroF1(y, pred, k) : Math.sqrt(mean(y.map((v, i) => (v - pred[i]) ** 2))), ms: performance.now() - t0 }
    if (task === 'classify') { r.confusion = range(k).map(() => new Array(k).fill(0)); y.forEach((t, i) => { (r.confusion as number[][])[t][pred[i]]++ }) }
    const d = X[0].length, lo = range(d).map(j => Math.min(...X.map(x => x[j]))), hi = range(d).map(j => Math.max(...X.map(x => x[j]))), pad = lo.map((l, j) => (hi[j] - l || 1) * 0.08)
    if (task === 'classify' && d === 2) { const g = train(m, X, y, params, k, e.seed), nx = 60, ny = 42, cells: number[] = []; for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) cells.push(g([lo[0] - pad[0] + ((i + 0.5) / nx) * (hi[0] - lo[0] + 2 * pad[0]), lo[1] - pad[1] + ((j + 0.5) / ny) * (hi[1] - lo[1] + 2 * pad[1])])); r.region = { nx, ny, cells } }
    if (task === 'regress' && d === 1) { const g = train(m, X, y, params, k, e.seed); r.curve = range(121).map(i => { const x = lo[0] + (i / 120) * (hi[0] - lo[0]); return [x, g([x])] }) }
    onResult(r)
  }
}
