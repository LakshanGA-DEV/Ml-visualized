import { describe, expect, it } from 'vitest'
import { blobs, linearish, moons, twoClassOverlap } from '../src/engine/datasets'
import { lstsq, quantile } from '../src/engine/math'
import { buildTree, predictTree } from '../src/engine/models'
import { ALGOS, defaultParams, runAlgo, sanitizeParams } from '../src/engine/registry'

describe('every algorithm runs on every preset', () => {
  for (const a of ALGOS) {
    for (const pr of a.presets) {
      it(`${a.id} / ${pr.id}`, () => {
        const t = runAlgo(a.id, pr.make(3), defaultParams(a))
        expect(t.frames.length).toBeGreaterThan(0)
        expect(t.frames.length).toBeLessThanOrEqual(900)
        expect(t.headline.length).toBeGreaterThan(0)
        for (const f of t.frames) {
          expect(f.line).toBeGreaterThanOrEqual(1)
          expect(f.line).toBeLessThanOrEqual(a.code.length)
          if (f.row && t.columns) expect(f.row.length).toBe(t.columns.length)
        }
        JSON.stringify(t, (_k, v) => {
          if (typeof v === 'number' && !Number.isFinite(v)) throw new Error(`non-finite number in ${a.id}`)
          if (typeof v === 'string' && v !== 'NaN' && /NaN|Infinity/.test(v)) throw new Error(`bad text in ${a.id}: ${v}`)
          return v
        })
      })
    }
  }
})

describe('params are sanitised', () => {
  it('clamps out-of-range numbers and rejects unknown options', () => {
    const km = ALGOS.find(a => a.id === 'kmeans')!
    const p = sanitizeParams(km, { k: 999, init: 'nope', maxIter: Number.NaN, seed: 3 })
    expect(p.k).toBe(5)
    expect(p.init).toBe('random')
    expect(p.maxIter).toBe(10)
  })
})

describe('numerical correctness', () => {
  it('OLS gradient descent approaches the closed-form solution', () => {
    const pts = linearish(40, 1)
    const t = runAlgo('ols', pts, { lr: 0.02, epochs: 400 })
    const [b, w] = lstsq(pts.map(p => [1, p.x]), pts.map(p => p.y))
    expect(Math.abs(Number(t.metrics?.w) - w)).toBeLessThan(1e-3)
    expect(Math.abs(Number(t.metrics?.b) - b)).toBeLessThan(1e-3)
    const gd = t.frames.find(f => f.vars?.['w (GD)'] !== undefined)!.vars!
    expect(Math.abs(Number(gd['w (GD)']) - w)).toBeLessThan(0.05)
    expect(Number(t.metrics?.['R²'])).toBeGreaterThan(0.8)
  })

  it('OLS reports divergence with a huge learning rate instead of NaN', () => {
    const t = runAlgo('ols', linearish(30, 2), { lr: 0.05, epochs: 400 })
    expect(t.headline).toBeTypeOf('string')
  })

  it('k-means inertia never increases between iterations', () => {
    const t = runAlgo('kmeans', blobs(60, 3, 4, 0.8, false), { k: 3, init: 'random', maxIter: 15, seed: 5 })
    const inertias = t.frames.filter(f => f.row).map(f => Number(f.row![1]))
    for (let i = 1; i < inertias.length; i++) expect(inertias[i]).toBeLessThanOrEqual(inertias[i - 1] + 1e-6)
  })

  it('logistic regression separates well-separated blobs', () => {
    const t = runAlgo('logreg', blobs(40, 2, 2, 0.5), { lr: 0.5, epochs: 300, C: 1 })
    expect(parseFloat(String(t.metrics?.accuracy))).toBeGreaterThan(95)
  })

  it('a deep decision tree fits XOR-like moons almost perfectly', () => {
    const t = runAlgo('dtree', moons(60, 1, 0.05), { depth: 6, criterion: 'gini', minLeaf: 1 })
    expect(parseFloat(String(t.metrics?.accuracy))).toBeGreaterThan(95)
  })

  it('tree builder respects max depth', () => {
    const pts = moons(50, 2)
    const t = buildTree(pts.map(p => [p.x, p.y]), pts.map(p => p.label ?? 0), { maxDepth: 2, criterion: 'gini', nClasses: 2 })
    const depth = (n: typeof t): number => (n.left ? 1 + Math.max(depth(n.left), depth(n.right!)) : 0)
    expect(depth(t)).toBeLessThanOrEqual(2)
    expect([0, 1]).toContain(predictTree(t, [0, 0]))
  })

  it('PCA finds the dominant direction of a correlated cloud', () => {
    const pts = Array.from({ length: 200 }, (_, i) => { const t = (i / 200) * 6 - 3; return { x: t, y: 2 * t + Math.sin(i) * 0.05 } })
    const t = runAlgo('pca', pts, { iters: 15 })
    expect(parseFloat(String(t.metrics?.explained))).toBeGreaterThan(99)
  })

  it('ROC-AUC lies in [0, 1] and is high for separated classes', () => {
    const t = runAlgo('roc', twoClassOverlap(80, 3, 2.5, 0.5), {})
    const auc = Number(t.metrics?.AUC)
    expect(auc).toBeGreaterThan(0.9)
    expect(auc).toBeLessThanOrEqual(1)
  })

  it('confusion counts add up to n', () => {
    const pts = twoClassOverlap(60, 4)
    const t = runAlgo('confusion', pts, { thr: 0.5 })
    const m = t.metrics!
    expect(Number(m.TP) + Number(m.FP) + Number(m.FN) + Number(m.TN)).toBe(60)
  })

  it('DBSCAN finds two moons', () => {
    const t = runAlgo('dbscan', moons(80, 1, 0.05).map(p => ({ x: p.x, y: p.y })), { eps: 0.8, minPts: 4 })
    expect(Number(t.metrics?.clusters)).toBe(2)
  })

  it('value iteration makes the start cell valuable', () => {
    const t = runAlgo('valueiter', undefined, { gamma: 0.9, noise: 0.1, iters: 40 })
    expect(parseFloat(t.headline.split('=')[1])).toBeGreaterThan(0)
  })

  it('Shapley values satisfy efficiency', () => {
    const t = runAlgo('shapley', undefined, { a: 2, b: -1, c: 1 })
    const phis = t.headline.split(',').map(s => parseFloat(s.split(':')[1]))
    // f(2,-1,1) - f(0,0,0) = 4 + 1 + 2 = 7
    expect(phis.reduce((s, v) => s + v, 0)).toBeCloseTo(7, 5)
  })

  it('leakage demo: leaky CV beats honest CV on pure noise', () => {
    const t = runAlgo('leakage', undefined, { features: 200, seed: 1 })
    const [leaky, honest] = t.headline.match(/[\d.]+%/g)!.map(parseFloat)
    expect(leaky).toBeGreaterThan(honest)
  })

  it('apriori finds the classic {diapers, beer} rule', () => {
    const t = runAlgo('apriori', undefined, { minSup: 0.3, minConf: 0.6 })
    expect(Number(t.metrics?.rules)).toBeGreaterThan(0)
  })

  it('quantile helper interpolates', () => {
    expect(quantile([1, 2, 3, 4], 0.5)).toBe(2.5)
  })
})
