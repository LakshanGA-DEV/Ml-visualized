// Plain (non-tracing) learners shared by several tracers.
import { argmax, dist2, sigmoid } from './math'
import type { Pt } from './types'
import type { Rng } from './math'

// ---------- logistic regression ----------
export interface LogOpts { lr?: number; epochs?: number; l2?: number; weights?: number[] }
/** Batch gradient descent; returns [bias, w1, w2, ...]. */
export function logisticFit(X: number[][], y: number[], o: LogOpts = {}): number[] {
  const { lr = 0.3, epochs = 300, l2 = 0, weights } = o
  const d = X[0]?.length ?? 0
  const w = new Array(d + 1).fill(0)
  const sw = weights ? weights.reduce((a, b) => a + b, 0) : X.length
  for (let e = 0; e < epochs; e++) {
    const g = new Array(d + 1).fill(0)
    for (let i = 0; i < X.length; i++) {
      const p = sigmoid(w[0] + X[i].reduce((s, v, j) => s + v * w[j + 1], 0))
      const err = (p - y[i]) * (weights ? weights[i] : 1)
      g[0] += err
      for (let j = 0; j < d; j++) g[j + 1] += err * X[i][j]
    }
    for (let j = 0; j <= d; j++) w[j] -= lr * (g[j] / sw + (j > 0 ? l2 * w[j] : 0))
  }
  return w
}
export const logisticProba = (w: number[], x: number[]) => sigmoid(w[0] + x.reduce((s, v, j) => s + v * w[j + 1], 0))

// ---------- k nearest neighbours ----------
export function knnPredict(train: Pt[], x: number, y: number, k: number): number {
  const near = train.map(p => ({ p, d: dist2(p.x, p.y, x, y) })).sort((a, b) => a.d - b.d).slice(0, k)
  const votes: Record<number, number> = {}
  for (const { p } of near) votes[p.label ?? 0] = (votes[p.label ?? 0] ?? 0) + 1
  let best = 0, bc = -1
  for (const [c, v] of Object.entries(votes)) if (v > bc) { bc = v; best = +c }
  return best
}

// ---------- CART trees ----------
export type Criterion = 'gini' | 'entropy' | 'mse'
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

export function impurity(y: number[], idx: number[], crit: Criterion, nClasses = 2, w?: number[]): number {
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

export function leafValue(y: number[], idx: number[], crit: Criterion, nClasses = 2, w?: number[]) {
  if (crit === 'mse') {
    let s = 0, ws = 0
    for (const i of idx) { const wi = w ? w[i] : 1; s += y[i] * wi; ws += wi }
    return { value: ws ? s / ws : 0 }
  }
  const dist = new Array(nClasses).fill(0)
  for (const i of idx) dist[y[i]] += w ? w[i] : 1
  return { value: argmax(dist), dist }
}

export interface Split { feat: number; thr: number; gain: number; left: number[]; right: number[]; impL: number; impR: number }

export function bestSplit(X: number[][], y: number[], idx: number[], o: TreeOpts, feats?: number[]): Split | null {
  const minLeaf = o.minLeaf ?? 1
  const parent = impurity(y, idx, o.criterion, o.nClasses, o.weights)
  const d = X[0].length
  const featList = feats ?? Array.from({ length: d }, (_, j) => j)
  let best: Split | null = null
  for (const f of featList) {
    const vals = Array.from(new Set(idx.map(i => X[i][f]))).sort((a, b) => a - b)
    for (let t = 0; t < vals.length - 1; t++) {
      const thr = (vals[t] + vals[t + 1]) / 2
      const left: number[] = [], right: number[] = []
      for (const i of idx) (X[i][f] <= thr ? left : right).push(i)
      if (left.length < minLeaf || right.length < minLeaf) continue
      const impL = impurity(y, left, o.criterion, o.nClasses, o.weights)
      const impR = impurity(y, right, o.criterion, o.nClasses, o.weights)
      const gain = parent - (left.length * impL + right.length * impR) / idx.length
      if (!best || gain > best.gain + 1e-12) best = { feat: f, thr, gain, left, right, impL, impR }
    }
  }
  return best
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
/** Binary targets from any labels: the largest class becomes 1, everything else 0. */
export function binaryLabels(pts: Pt[]): { y: number[]; ok: boolean } {
  const raw = pts.map(p => p.label ?? 0)
  const classes = Array.from(new Set(raw)).sort((a, b) => a - b)
  const top = classes[classes.length - 1]
  return { y: raw.map(v => (classes.length > 1 && v === top ? 1 : 0)), ok: classes.length > 1 }
}
export const labels = (pts: Pt[]) => pts.map(p => p.label ?? 0)
export const nClassesOf = (pts: Pt[]) => Math.max(1, ...pts.map(p => (p.label ?? 0) + 1))
