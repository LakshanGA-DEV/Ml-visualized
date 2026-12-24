// Checks against theory, for visualisers that no library can confirm number by number.
import { describe, expect, it } from 'vitest'
import { netForward, netGrad, netLoss, normInv, erfc, svdImage, svdOf, type Net } from '../src/engine/algorithms/models-extra'
import { blobs, linearish, moons, twoClassOverlap } from '../src/engine/datasets'
import { rng } from '../src/engine/math'
import { logisticFit } from '../src/engine/models'
import { ALGO_BY_ID, runAlgo } from '../src/engine/registry'

const rows = (id: string, data: unknown, p = {}) => runAlgo(id, data as never, p).frames.filter(f => f.row).map(f => f.row!)
const pct = (v: unknown) => parseFloat(String(v))

describe('neural network', () => {
  it('backpropagation equals the numerical gradient', () => {
    const pts = moons(20, 1, 0.1), X = pts.map(p => [p.x, p.y]), y = pts.map(p => p.label ?? 0), g = rng(4)
    for (const kind of ['tanh', 'relu'] as const) {
      const N: Net = { W1: [0, 1, 2].map(() => [g.normal(), g.normal()]), b1: [0.1, -0.2, 0.3], w2: [g.normal(), g.normal(), g.normal()], b2: 0.05 }, G = netGrad(N, X, y, kind), h = 1e-6
      const num = (get: () => number, set: (v: number) => void) => { const v = get(); set(v + h); const a = netLoss(N, X, y, kind); set(v - h); const b = netLoss(N, X, y, kind); set(v); return (a - b) / (2 * h) }
      N.W1.forEach((w, j) => w.forEach((_, k) => expect(num(() => w[k], v => { w[k] = v })).toBeCloseTo(G.W1[j][k], 6)))
      N.b1.forEach((_, j) => expect(num(() => N.b1[j], v => { N.b1[j] = v })).toBeCloseTo(G.b1[j], 6))
      N.w2.forEach((_, j) => expect(num(() => N.w2[j], v => { N.w2[j] = v })).toBeCloseTo(G.w2[j], 6))
      expect(num(() => N.b2, v => { N.b2 = v })).toBeCloseTo(G.b2, 6)
      expect(netForward(N, X[0], kind).p).toBeGreaterThan(0)
    }
  })
  it('learns moons, rings and XOR, which no straight line can', () => {
    for (const preset of ['moons', 'rings', 'xor']) {
      const acc = [1, 2, 3].map(seed => pct(runAlgo("mlp", ALGO_BY_ID.mlp.presets.find(q => q.id === preset)!.make(3), { seed, hidden: 8, epochs: 1500 }).metrics?.accuracy))
      expect(Math.max(...acc), preset).toBeGreaterThan(95)
    }
  })
})

describe('statistics', () => {
  it('variance of a degree-d fit is σ²(d+1)/n, and the parts add up to the measured error', () => {
    for (const r of rows('bvd', null, { n: 20, sigma: 0.7, maxDeg: 8, seed: 1 })) {
      const [d, bias, variance, sum, measured] = r.map(Number)
      expect(Math.abs(variance - (0.49 * (d + 1)) / 20) / ((0.49 * (d + 1)) / 20)).toBeLessThan(0.12)
      expect(Math.abs(bias + variance + 0.49 - sum)).toBeLessThan(2e-3)
      expect(Math.abs(measured - sum) / sum).toBeLessThan(0.08)
    }
  })
  it('normal quantiles and the error function', () => {
    expect(normInv(0.975)).toBeCloseTo(1.959964, 5); expect(normInv(0.01)).toBeCloseTo(-2.326348, 5); expect(normInv(0.5)).toBeCloseTo(0, 9)
    expect(erfc(1)).toBeCloseTo(0.1572992, 6); expect(erfc(0)).toBeCloseTo(1, 6); expect(erfc(-0.5)).toBeCloseTo(1.5204999, 6)
  })
  it('conformal intervals cover at least the promised share on average', () => {
    const cov = Array.from({ length: 60 }, (_, s) => pct(runAlgo('conformal', linearish(150, s + 1, 1.2, 1, 1.2), { alpha: 0.1, seed: s + 1 }).metrics?.coverage))
    const avg = cov.reduce((a, b) => a + b, 0) / cov.length
    expect(avg).toBeGreaterThan(88.5); expect(avg).toBeLessThan(94)
  })
  it('missing-data mechanisms behave as named', () => {
    const err = (kind: string) => { const seeds = Array.from({ length: 25 }, (_, i) => i + 1).map(seed => rows('mechanisms', null, { kind, seed })); return [1, 2].map(k => seeds.reduce((s, r) => s + Number(r[k][2]), 0) / seeds.length) }
    const [mcar] = err('mcar'), [marDrop, marFix] = err('mar'), [mnarDrop, mnarFix] = err('mnar')
    expect(Math.abs(mcar)).toBeLessThan(0.6)
    expect(marDrop).toBeLessThan(-5); expect(Math.abs(marFix)).toBeLessThan(0.8)
    expect(mnarDrop).toBeLessThan(-5); expect(mnarFix).toBeLessThan(-2)
  })
  it('a biased sample stays wrong however large it is; a fair or reweighted one does not', () => {
    const e = (where: string) => Math.abs(Number(runAlgo('sampling', undefined, { where, seed: 5 }).metrics?.error))
    expect(e('library')).toBeGreaterThan(1); expect(e('random')).toBeLessThan(0.1); expect(e('fixed')).toBeLessThan(0.1)
  })
})

describe('models', () => {
  it('the logistic optimum has zero gradient', () => {
    const pts = twoClassOverlap(60, 3), X = pts.map(p => [p.x, p.y]), y = pts.map(p => p.label ?? 0), w = logisticFit(X, y, { C: 0.7 })
    const g = [0, w[1], w[2]]
    X.forEach((x, i) => { const e = 0.7 * (1 / (1 + Math.exp(-(w[0] + w[1] * x[0] + w[2] * x[1]))) - y[i]); g[0] += e; g[1] += e * x[0]; g[2] += e * x[1] })
    g.forEach(v => expect(Math.abs(v)).toBeLessThan(1e-7))
  })
  it('SVD rebuilds the picture and its layers are orthogonal', () => {
    for (const name of ['face', 'cross', 'plaid', 'noise']) {
      const A = svdImage(name), { U, S, V } = svdOf(A)
      A.forEach((r, i) => r.forEach((v, j) => expect(S.reduce((s, sv, k) => s + sv * U[i][k] * V[j][k], 0)).toBeCloseTo(v, 9)))
      expect(V.reduce((s, r) => s + r[0] * r[1], 0)).toBeCloseTo(0, 9)
    }
    expect(svdOf(svdImage('plaid')).S.filter(s => s > 0.02)).toHaveLength(2)
  })
  it('drift is caught soon after a sudden change, rarely without one, and retraining repairs accuracy', () => {
    const seeds = Array.from({ length: 30 }, (_, i) => i + 1), at = (type: string, fix = 'yes') => seeds.map(seed => runAlgo('cdrift', undefined, { type, fix, seed }).metrics!)
    const s = at('sudden'), found = s.map(m => Number(m['detected at'])).filter(t => t >= 300 && t < 360)
    expect(found.length).toBeGreaterThanOrEqual(25)
    expect(at('none').filter(m => m['detected at'] === 'never').length).toBeGreaterThanOrEqual(20)
    const avg = (ms: typeof s) => ms.reduce((a, m) => a + pct(m.end), 0) / ms.length
    expect(avg(s)).toBeGreaterThan(85); expect(avg(at('sudden', 'no'))).toBeLessThan(60)
  })
  it('SMOTE points lie on segments between two real positives', () => {
    for (const f of runAlgo('imbalance', twoClassOverlap(150, 3, 1.4, 0.5), { fix: 'smote', ratio: 0.1 }).frames.filter(q => q.note.startsWith('New synthetic'))) {
      const p = f.panels[0]
      if (p.kind !== 'plane') throw new Error('no plot')
      const l = p.lines![0], n = p.points!.at(-1)!, cross = (l.x2 - l.x1) * (n.y - l.y1) - (l.y2 - l.y1) * (n.x - l.x1)
      expect(Math.abs(cross)).toBeLessThan(0.05)
    }
  })
  it('with enough episodes Q-learning acts like value iteration without slipping', () => {
    const v = Number(runAlgo('valueiter', undefined, { gamma: 0.9, noise: 0, iters: 40 }).headline.split('=')[1])
    const last = runAlgo('qlearn', undefined, { episodes: 600, alpha: 0.5, gamma: 0.9, eps: 0.2 }).frames.at(-1)!.panels[0]
    if (last.kind !== 'grid') throw new Error('no grid')
    expect(last.cells[3 * 5].v).toBeCloseTo(v, 2)
  })
  it('one-vs-one trains k(k-1)/2 models', () => { expect(runAlgo('ovr', blobs(72, 4, 1, 0.9), { scheme: 'ovo' }).metrics?.models).toBe(6); expect(runAlgo('ovr', blobs(72, 4, 1, 0.9), {}).metrics?.models).toBe(4) })
})
