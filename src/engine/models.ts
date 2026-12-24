// Plain (non-tracing) learners shared by several tracers.
import { argmax, dist2, mean, rng, sigmoid, solve, std } from './math'
import type { Pt } from './types'
import type { Rng } from './math'

// ---------- feature scaling ----------
export interface Scaler {
  /** false when the features were already on a friendly scale and nothing was changed */
  on: boolean
  apply: (x: number[]) => number[]
  /** turn [bias, w1, w2, ...] learned on scaled features into weights for the original units */
  unscale: (w: number[]) => number[]
}
/**
 * Gradient descent and kernels break on raw exam marks or incomes, so standardise such features first.
 * Features that are already small and roughly centred are left alone, which keeps the numbers easy to follow.
 */
export function autoScaler(X: number[][]): Scaler {
  const cols = (X[0] ?? []).map((_, j) => X.map(row => row[j]))
  const mu = cols.map(mean), sd = cols.map(c => { const s = std(c); return s > 1e-12 ? s : 1 })
  const on = cols.some((c, j) => Math.abs(mu[j]) > 6 || sd[j] > 8 || (sd[j] < 0.1 && std(c) > 1e-12))
  if (!on) return { on, apply: x => x, unscale: w => w }
  return {
    on,
    apply: x => x.map((v, j) => (v - mu[j]) / sd[j]),
    unscale: w => [w[0] - mu.reduce((s, m, j) => s + (w[j + 1] * m) / sd[j], 0), ...sd.map((s, j) => w[j + 1] / s)],
  }
}
export const SCALE_NOTE = ' These features are on a large or uneven scale, so they are standardised first (see M019); results are shown in the original units.'

// ---------- logistic regression ----------
interface LogOpts { C?: number; weights?: number[] }
const softplus = (z: number) => (z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z)))
const maxAbs = (a: number[]) => a.reduce((m, v) => Math.max(m, Math.abs(v)), 0)

/**
 * Minimise a convex function by Newton's method with step halving.
 * `parts` returns the gradient and Hessian, `cost` the objective.
 */
function newton(size: number, parts: (w: number[]) => { g: number[]; H: number[][] }, cost: (w: number[]) => number): number[] {
  let w: number[] = new Array(size).fill(0), f = cost(w)
  for (let it = 0; it < 60; it++) {
    const { g, H } = parts(w)
    if (maxAbs(g) < 1e-9) break
    for (let j = 0; j < size; j++) H[j][j] += 1e-9
    const step = solve(H, g)
    let t = 1, next = w, fn = Infinity
    while (t > 1e-8) {
      next = w.map((v, j) => v - t * step[j]); fn = cost(next)
      if (fn <= f) break
      t /= 2
    }
    if (!(fn <= f)) break
    const moved = maxAbs(step) * t
    w = next; f = fn
    if (moved < 1e-9 * (1 + maxAbs(w))) break
  }
  return w
}

/**
 * Exact L2-regularised logistic regression: minimises ½‖w‖² + C·Σ log-loss with a free intercept,
 * the objective scikit-learn's LogisticRegression uses. Returns [bias, w1, w2, ...].
 */
export function logisticFit(X: number[][], y: number[], o: LogOpts = {}): number[] {
  const { C = 1, weights } = o, d = X[0]?.length ?? 0, n = X.length
  const z = (w: number[], x: number[]) => { let s = w[0]; for (let j = 0; j < d; j++) s += w[j + 1] * x[j]; return s }
  const cost = (w: number[]) => {
    let s = 0
    for (let i = 0; i < n; i++) { const v = z(w, X[i]); s += (weights ? weights[i] : 1) * (softplus(v) - y[i] * v) }
    let r = 0
    for (let j = 1; j <= d; j++) r += w[j] * w[j]
    return C * s + r / 2
  }
  const parts = (w: number[]) => {
    const g = new Array(d + 1).fill(0), H = Array.from({ length: d + 1 }, () => new Array(d + 1).fill(0))
    for (let i = 0; i < n; i++) {
      const p = 1 / (1 + Math.exp(-z(w, X[i]))), c = C * (weights ? weights[i] : 1), e = c * (p - y[i]), q = c * p * (1 - p)
      for (let a = 0; a <= d; a++) {
        const xa = a ? X[i][a - 1] : 1
        g[a] += e * xa
        for (let b = 0; b <= a; b++) H[a][b] += q * xa * (b ? X[i][b - 1] : 1)
      }
    }
    for (let a = 0; a <= d; a++) { for (let b = 0; b < a; b++) H[b][a] = H[a][b]; if (a) { g[a] += w[a]; H[a][a] += 1 } }
    return { g, H }
  }
  return newton(d + 1, parts, cost)
}
export const logisticProba = (w: number[], x: number[]) => sigmoid(w[0] + x.reduce((s, v, j) => s + v * w[j + 1], 0))

export const softmaxOf = (z: number[]) => { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s) }

/** Exact multinomial logistic regression with the same objective as scikit-learn. One [bias, w...] row per class. */
export function softmaxFit(X: number[][], y: number[], k: number, C = 1): number[][] {
  const d = (X[0]?.length ?? 0) + 1, n = X.length, R = X.map(x => [1, ...x])
  const scores = (w: number[], i: number) => Array.from({ length: k }, (_, c) => { let s = 0; for (let j = 0; j < d; j++) s += w[c * d + j] * R[i][j]; return s })
  const cost = (w: number[]) => {
    let s = 0, r = 0
    for (let i = 0; i < n; i++) { const z = scores(w, i), m = Math.max(...z); s += m + Math.log(z.reduce((a, v) => a + Math.exp(v - m), 0)) - z[y[i]] }
    w.forEach((v, j) => { if (j % d) r += v * v })
    return C * s + r / 2
  }
  const parts = (w: number[]) => {
    const D = k * d, g = new Array(D).fill(0), H = Array.from({ length: D }, () => new Array(D).fill(0))
    for (let i = 0; i < n; i++) {
      const p = softmaxOf(scores(w, i))
      for (let a = 0; a < k; a++) {
        const e = C * (p[a] - (y[i] === a ? 1 : 0))
        for (let j = 0; j < d; j++) g[a * d + j] += e * R[i][j]
        for (let b = 0; b < k; b++) {
          const q = C * p[a] * ((a === b ? 1 : 0) - p[b])
          for (let j = 0; j < d; j++) for (let l = 0; l < d; l++) H[a * d + j][b * d + l] += q * R[i][j] * R[i][l]
        }
      }
    }
    for (let j = 0; j < D; j++) { if (j % d) { g[j] += w[j]; H[j][j] += 1 } else H[j][j] += 1e-7 } // intercepts are only defined up to a shift
    return { g, H }
  }
  const w = newton(k * d, parts, cost)
  return Array.from({ length: k }, (_, c) => w.slice(c * d, (c + 1) * d))
}
export const linearScores = (W: number[][], x: number[]) => W.map(w => w.reduce((s, v, j) => s + v * (j ? x[j - 1] : 1), 0))

/** Logistic classifier for any number of classes: a sigmoid for two, softmax for more. */
export function logisticClassifier(X: number[][], y: number[], nClasses: number, o: LogOpts = {}): (x: number[]) => number {
  if (nClasses <= 2) { const w = logisticFit(X, y, o); return x => (logisticProba(w, x) >= 0.5 ? 1 : 0) }
  const W = softmaxFit(X, y, nClasses, o.C)
  return x => argmax(linearScores(W, x))
}

// ---------- support vector machine ----------
export interface SmoState { al: number[]; E: number[]; i: number; j: number; gap: number; it: number }
/**
 * Sequential minimal optimisation with the maximal violating pair, the rule LIBSVM is built on.
 * K is the kernel matrix, y holds ±1. `onStep` sees every update.
 */
export function smo(K: number[][], y: number[], C: number, onStep?: (s: SmoState) => void, tol = 1e-3, limit = 20000) {
  const n = y.length, al: number[] = new Array(n).fill(0), E = y.map(v => -v)
  const up = (i: number) => (y[i] > 0 ? al[i] < C : al[i] > 0), down = (i: number) => (y[i] > 0 ? al[i] > 0 : al[i] < C)
  const pair = () => {
    let i = -1, j = -1
    for (let t = 0; t < n; t++) { if (up(t) && (i < 0 || E[t] < E[i])) i = t; if (down(t) && (j < 0 || E[t] > E[j])) j = t }
    return { i, j, gap: i < 0 || j < 0 ? 0 : E[j] - E[i] }
  }
  const bias = () => {
    let s = 0, m = 0
    for (let i = 0; i < n; i++) if (al[i] > 1e-8 * C && al[i] < C * (1 - 1e-8)) { s += E[i]; m++ }
    if (m) return -s / m
    const { i, j } = pair()
    return i < 0 || j < 0 ? 0 : -(E[i] + E[j]) / 2
  }
  let it = 0, gap = Infinity
  while (it < limit) {
    const s = pair()
    gap = s.gap
    if (gap < tol) break
    const { i, j } = s, eta = Math.max(1e-12, K[i][i] + K[j][j] - 2 * K[i][j])
    const t = Math.min(gap / eta, y[i] > 0 ? C - al[i] : al[i], y[j] > 0 ? al[j] : C - al[j])
    al[i] = Math.min(C, Math.max(0, al[i] + y[i] * t)); al[j] = Math.min(C, Math.max(0, al[j] - y[j] * t))
    for (let q = 0; q < n; q++) E[q] += t * (K[i][q] - K[j][q])
    it++
    onStep?.({ al, E, i, j, gap, it })
  }
  return { al, bias, it, gap, done: it < limit }
}

// ---------- k nearest neighbours ----------
export function knnPredict(train: Pt[], x: number, y: number, k: number): number {
  const near = train.map(p => ({ p, d: dist2(p.x, p.y, x, y) })).sort((a, b) => a.d - b.d).slice(0, k)
  const votes: Record<number, number> = {}
  for (const { p } of near) votes[p.label ?? 0] = (votes[p.label ?? 0] ?? 0) + 1
  let best = 0, bc = -1
  for (const [c, v] of Object.entries(votes)) if (v > bc) { bc = v; best = +c }
  return best
}

// ---------- k-means ----------
/** k-means++ with several restarts, keeping the lowest inertia, like KMeans(n_init=...). */
export function kmeansFit(pts: Pt[], k: number, restarts = 10, seed = 1): { lab: number[]; C: [number, number][]; inertia: number } {
  const g = rng(seed), n = pts.length
  let best = { lab: new Array<number>(n).fill(0), C: [] as [number, number][], inertia: Infinity }
  for (let t = 0; t < restarts; t++) {
    const first = pts[g.int(n)]
    let C: [number, number][] = [[first.x, first.y]]
    while (C.length < k) {
      const d = pts.map(q => Math.min(...C.map(c => dist2(q.x, q.y, c[0], c[1]))))
      let u = g.next() * d.reduce((a, b) => a + b, 0), i = 0
      while (u > d[i] && i < n - 1) { u -= d[i]; i++ }
      C.push([pts[i].x, pts[i].y])
    }
    let lab: number[] = []
    for (let it = 0; it < 100; it++) {
      const next = pts.map(q => argmax(C.map(c => -dist2(q.x, q.y, c[0], c[1]))))
      if (next.every((v, i) => v === lab[i])) break
      lab = next
      C = C.map((c, j) => { const m = pts.filter((_, i) => lab[i] === j); return m.length ? [mean(m.map(q => q.x)), mean(m.map(q => q.y))] : c })
    }
    const inertia = pts.reduce((s, q, i) => s + dist2(q.x, q.y, C[lab[i]][0], C[lab[i]][1]), 0)
    if (inertia < best.inertia - 1e-12) best = { lab, C, inertia }
  }
  return best
}

// ---------- CART trees ----------
type Criterion = 'gini' | 'entropy' | 'mse'
export interface TreeNode {
  id: string
  depth: number
  n: number
  impurity: number
  /** class index (classification) or mean (regression) */
  value: number
  dist?: number[]
  feat?: number
  thr?: number
  left?: TreeNode
  right?: TreeNode
}
export interface TreeOpts { maxDepth: number; minLeaf?: number; criterion: Criterion; nClasses?: number; weights?: number[]; maxFeatures?: number; rng?: Rng }

function impurity(y: number[], idx: number[], crit: Criterion, nClasses = 2, w?: number[]): number {
  if (!idx.length) return 0
  if (crit === 'mse') {
    let s = 0, ws = 0
    for (const i of idx) { const wi = w ? w[i] : 1; s += y[i] * wi; ws += wi }
    const m = s / ws
    let v = 0
    for (const i of idx) v += (w ? w[i] : 1) * (y[i] - m) ** 2
    return v / ws
  }
  const cnt = new Array(nClasses).fill(0)
  let tot = 0
  for (const i of idx) { const wi = w ? w[i] : 1; cnt[y[i]] += wi; tot += wi }
  if (crit === 'gini') return 1 - cnt.reduce((s, c) => s + (c / tot) ** 2, 0)
  return -cnt.reduce((s, c) => (c > 0 ? s + (c / tot) * Math.log2(c / tot) : s), 0)
}

function leafValue(y: number[], idx: number[], crit: Criterion, nClasses = 2, w?: number[]) {
  if (crit === 'mse') {
    let s = 0, ws = 0
    for (const i of idx) { const wi = w ? w[i] : 1; s += y[i] * wi; ws += wi }
    return { value: ws ? s / ws : 0 }
  }
  const dist = new Array(nClasses).fill(0)
  for (const i of idx) dist[y[i]] += w ? w[i] : 1
  return { value: argmax(dist), dist }
}

interface Split { feat: number; thr: number; gain: number; left: number[]; right: number[]; impL: number; impR: number }

/** Best threshold over the given features: sort once per feature, then update running totals. O(d · n log n). */
function bestSplit(X: number[][], y: number[], idx: number[], o: TreeOpts, feats?: number[]): Split | null {
  const minLeaf = o.minLeaf ?? 1, n = idx.length, k = o.nClasses ?? 2, mse = o.criterion === 'mse', W = o.weights
  const parent = impurity(y, idx, o.criterion, k, W)
  const wt = (i: number) => (W ? W[i] : 1)
  let total = 0, mid = 0
  for (const i of idx) { total += wt(i); mid += wt(i) * y[i] }
  mid /= total // centring keeps the running squares accurate
  // impurity from running totals: class weights for gini and entropy; sum and sum of squares for mse
  const measure = (a: number[], w: number) => {
    if (w <= 0) return 0
    if (mse) return Math.max(0, a[1] / w - (a[0] / w) ** 2)
    let r = o.criterion === 'gini' ? 1 : 0
    for (const c of a) { const q = c / w; if (o.criterion === 'gini') r -= q * q; else if (c > 0) r -= q * Math.log2(q) }
    return r
  }
  const add = (a: number[], i: number, sign: number) => { const w = sign * wt(i); if (mse) { const v = y[i] - mid; a[0] += w * v; a[1] += w * v * v } else a[y[i]] += w }
  const size = mse ? 2 : k, all = new Array(size).fill(0)
  for (const i of idx) add(all, i, 1)
  let best: { f: number; thr: number; gain: number; cut: number; order: number[]; impL: number; impR: number } | null = null
  for (const f of feats ?? Array.from({ length: X[0].length }, (_, q) => q)) {
    const order = idx.slice().sort((a, b) => X[a][f] - X[b][f]), L = new Array(size).fill(0), R = all.slice()
    let wl = 0
    for (let c = 1; c < n; c++) {
      const i = order[c - 1]
      add(L, i, 1); add(R, i, -1); wl += wt(i)
      const a = X[i][f], b = X[order[c]][f]
      if (a === b || c < minLeaf || n - c < minLeaf) continue
      const impL = measure(L, wl), impR = measure(R, total - wl), gain = parent - (wl * impL + (total - wl) * impR) / total
      if (!best || gain > best.gain + 1e-12) best = { f, thr: (a + b) / 2, gain, cut: c, order, impL, impR }
    }
  }
  if (!best) return null
  const { f, thr } = best, left: number[] = [], right: number[] = []
  for (const i of idx) (X[i][f] <= thr ? left : right).push(i)
  return { feat: f, thr, gain: best.gain, left, right, impL: best.impL, impR: best.impR }
}

export function buildTree(X: number[][], y: number[], o: TreeOpts, idx?: number[], depth = 0, id = 'r'): TreeNode {
  const ids = idx ?? X.map((_, i) => i)
  const node: TreeNode = { id, depth, n: ids.length, impurity: impurity(y, ids, o.criterion, o.nClasses, o.weights), ...leafValue(y, ids, o.criterion, o.nClasses, o.weights) }
  if (depth >= o.maxDepth || node.impurity < 1e-9 || ids.length < 2 * (o.minLeaf ?? 1)) return node
  let feats: number[] | undefined
  if (o.maxFeatures && o.rng) feats = o.rng.shuffle(Array.from({ length: X[0].length }, (_, j) => j)).slice(0, o.maxFeatures)
  const s = bestSplit(X, y, ids, o, feats)
  if (!s || s.gain <= 1e-12) return node
  node.feat = s.feat
  node.thr = s.thr
  node.left = buildTree(X, y, o, s.left, depth + 1, id + 'L')
  node.right = buildTree(X, y, o, s.right, depth + 1, id + 'R')
  return node
}

export function predictTree(node: TreeNode, x: number[]): number {
  let cur = node
  while (cur.left && cur.right && cur.feat !== undefined) cur = x[cur.feat] <= (cur.thr as number) ? cur.left : cur.right
  return cur.value
}

export const toXY = (pts: Pt[]) => pts.map(p => [p.x, p.y])
/** Binary targets from any labels: the largest class becomes 1, everything else 0. `note` says so when it matters. */
export function binaryLabels(pts: Pt[]): { y: number[]; ok: boolean; note: string } {
  const raw = pts.map(p => p.label ?? 0)
  const classes = Array.from(new Set(raw)).sort((a, b) => a - b)
  const top = classes[classes.length - 1]
  return { y: raw.map(v => (classes.length > 1 && v === top ? 1 : 0)), ok: classes.length > 1, note: classes.length > 2 ? ` This is a two-class method, so class ${top} is the positive class and every other class counts as negative.` : '' }
}
export const labels = (pts: Pt[]) => pts.map(p => p.label ?? 0)
export const nClassesOf = (pts: Pt[]) => Math.max(1, ...pts.map(p => (p.label ?? 0) + 1))
