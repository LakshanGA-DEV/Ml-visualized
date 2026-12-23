// One test per bug that was found and fixed, plus the helpers behind the interface.
import { describe, expect, it } from 'vitest'
import { blobs, linearish, moons, series, twoClassOverlap } from '../src/engine/datasets'
import { autoScaler } from '../src/engine/models'
import { ALGO_BY_ID, defaultParams, runAlgo, sanitizeParams, specsFor } from '../src/engine/registry'
import { FAINT, type Params, type Pt } from '../src/engine/types'
import { decodeBackup, encodeBackup, useStore } from '../src/store'
import { regionRuns } from '../src/viz/Plane'

const pct = (v: unknown) => parseFloat(String(v))
const toMarks = (pts: Pt[]) => pts.map(p => ({ ...p, x: p.x * 10 + 55, y: p.y * 10 + 55 }))
const three = blobs(36, 3, 2)
const rowsOf = (id: string, data: unknown, p: Params) => runAlgo(id, data as never, p).frames.filter(f => f.row).map(f => f.row!)

describe('more than two classes', () => {
  it('stratified folds keep every class in every fold', () => {
    const mixes = rowsOf('kfold', three, { k: 4, scheme: 'strat' }).map(r => String(r[3]))
    expect(mixes).toHaveLength(4)
    for (const m of mixes) for (const share of m.replace('%', '').split(' / ')) expect(Math.abs(pct(share) - 100 / 3)).toBeLessThan(12)
  })
  it('cross-validation, grid search and AdaBoost learn well-separated classes', () => {
    expect(pct(runAlgo('kfold', three, { k: 4, scheme: 'strat' }).metrics?.mean)).toBeGreaterThan(0.9)
    expect(pct(runAlgo('gridsearch', three, {}).metrics?.best)).toBeGreaterThan(0.85)
    expect(pct(runAlgo('adaboost', three, {}).metrics?.accuracy)).toBeGreaterThan(90)
  })
  it('two-class methods say which class is positive', () => {
    for (const id of ['logreg', 'svm', 'confusion', 'roc', 'adaboost', 'kernelLift', 'active']) expect(runAlgo(id, three, {}).frames[0].note, id).toContain('class 2 is the positive class')
  })
})

describe('data on any scale', () => {
  it('leaves small, centred features untouched and scales the rest', () => {
    expect(autoScaler([[0, 1], [1, -1], [-1, 0]]).on).toBe(false)
    const sc = autoScaler([[50, 60], [70, 80], [90, 40]])
    expect(sc.on).toBe(true)
    const w = [0.3, 1.2, -0.7], x = [63, 71], z = sc.apply(x), u = sc.unscale(w)
    expect(u[0] + u[1] * x[0] + u[2] * x[1]).toBeCloseTo(w[0] + w[1] * z[0] + w[2] * z[1], 10)
  })
  it('classifiers do as well on marks out of 100 as on the same small-scale data', () => {
    const pts = twoClassOverlap(60, 3, 2.5)
    for (const id of ['logreg', 'softmax', 'svm']) {
      const a = pct(runAlgo(id, pts, {}).metrics?.accuracy), b = pct(runAlgo(id, toMarks(pts), {}).metrics?.accuracy)
      expect(Math.abs(a - b), id).toBeLessThanOrEqual(5)
    }
  })
  it('eps and query sliders follow the data', () => {
    const db = ALGO_BY_ID.dbscan, small = moons(80, 7, 0.05, true), big = toMarks(small)
    expect(specsFor(db, small)).toEqual(db.params)
    const eps = specsFor(db, big)[0]
    if (eps.type !== 'range') throw new Error('eps is a slider')
    expect(eps.max).toBeGreaterThan(10)
    // a value saved for the small data is replaced by a sensible default, not clamped to the minimum
    expect(sanitizeParams(db, { eps: 0.75, minPts: 4 }, big).eps).toBe(eps.default)
    for (const d of [small, big]) expect(runAlgo('dbscan', d, d === big ? { eps: 0.75 } : {}).metrics?.clusters).toBe(2)
    const qx = Number(sanitizeParams(ALGO_BY_ID.knn, defaultParams(ALGO_BY_ID.knn), toMarks(three)).qx)
    expect(qx).toBeGreaterThan(20)
  })
  it('keeps slider defaults inside their own range at every scale', () => {
    for (const a of Object.values(ALGO_BY_ID)) if (a.params.some(p => p.type === 'range' && p.fit)) for (const f of [1e-3, 0.1, 7, 1e4]) {
      for (const s of specsFor(a, three.map(p => ({ ...p, x: p.x * f, y: p.y * f })))) if (s.type === 'range') {
        expect(s.min, `${a.id} ${s.key} ×${f}`).toBeLessThan(s.max)
        expect(s.default).toBeGreaterThanOrEqual(s.min)
        expect(s.default).toBeLessThanOrEqual(s.max)
      }
    }
  })
})

describe('small and messy inputs', () => {
  it('forecasts at least one future step even for the shortest series', () => {
    for (const method of ['ar', 'ma', 'ses']) for (const n of [8, 10, 15, 24]) expect(rowsOf('forecast', series(n, 1), { method }).length, `${method} n=${n}`).toBeGreaterThan(0)
  })
  it('knowledge tracing reads only real answers', () => {
    expect(rowsOf('bkt', null, { answers: '1, 1, ' })).toHaveLength(2)
    expect(runAlgo('bkt', null, { answers: 'none' }).headline).toContain('Enter')
  })
  it('ranking metrics never exceed 1, even with repeated items', () => {
    const h = runAlgo('reckit', null, { recs: 'Up, up, Coco, Up', rel: 'up', k: 4 }).headline
    for (const v of h.match(/ (\d(?:\.\d+)?)/g)!.map(Number)) expect(v).toBeLessThanOrEqual(1)
  })
  it('imputation falls back to the mean when rows share no column', () => {
    const t = runAlgo('impute', { columns: ['a', 'b'], rows: [[1, null], [null, 2], [null, 6]] }, { strategy: 'knn' })
    expect(rowsOf('impute', { columns: ['a', 'b'], rows: [[1, null], [null, 2], [null, 6]] }, { strategy: 'knn' }).find(r => r[0] === 'b')?.[2]).toBe('4')
    expect(t.frames.some(f => f.note.includes('fall back'))).toBe(true)
  })
})

describe('teaching details', () => {
  it('k-means++ starts from real data points', () => {
    const pts = blobs(45, 3, 7, 0.8, false)
    for (let seed = 1; seed <= 20; seed++) {
      const C = String(runAlgo('kmeans', pts, { init: 'plus', seed }).frames[0].vars!.C)
      for (const [, x, y] of C.matchAll(/\((-?[\d.]+), (-?[\d.]+)\)/g)) expect(pts.some(p => p.x === +x && p.y === +y), `seed ${seed}: (${x}, ${y})`).toBe(true)
    }
  })
  it('the default DBSCAN demo shows two moons', () => {
    const seeds = Array.from({ length: 40 }, (_, i) => i + 1), db = ALGO_BY_ID.dbscan
    const two = seeds.filter(s => runAlgo('dbscan', db.presets[0].make(s), {}).metrics?.clusters === 2).length
    expect(two).toBeGreaterThanOrEqual(34)
    expect(runAlgo('dbscan', undefined, {}).metrics?.clusters).toBe(2) // what a first-time visitor sees
  })
  it('imbalance demo never invents real points', () => {
    const pts = twoClassOverlap(100, 2, 1.4, 0.2), t = runAlgo('imbalance', pts, { fix: 'none', ratio: 0.5 })
    const shown = t.frames[0].panels[0]
    if (shown.kind !== 'plane') throw new Error('expected a plot')
    expect(shown.points!.every(q => pts.some(p => Math.abs(p.x - q.x) < 1e-6 && Math.abs(p.y - q.y) < 1e-6))).toBe(true)
  })
  it('SVM shades the margin differently, as its legend says', () => {
    const last = runAlgo('svm', twoClassOverlap(40, 2, 2), { C: 1 }).frames.at(-1)!.panels[0]
    if (last.kind !== 'plane') throw new Error('expected a plot')
    expect(new Set(last.region!.cells)).toEqual(new Set([0, 1, FAINT, FAINT + 1]))
  })
  it('gradient descent only reports divergence when it diverges', () => {
    const big = linearish(20, 1).map(p => ({ x: p.x, y: p.y * 1e6 }))
    expect(runAlgo('ols', big, {}).headline).not.toContain('Diverged')
  })
})

describe('interface helpers', () => {
  it('region runs cover exactly the coloured cells', () => {
    const region = { nx: 4, ny: 2, cells: [0, 0, 1, -1, -1, 1, 1, 1] }
    expect(regionRuns(region)).toEqual([{ c: 0, i: 0, j: 0, len: 2 }, { c: 1, i: 2, j: 0, len: 1 }, { c: 1, i: 1, j: 1, len: 3 }])
  })
  it('progress survives a backup round trip and merges', () => {
    const p = { M001: [true, false, true, false] }
    expect(decodeBackup(encodeBackup(p))).toEqual(p)
    useStore.setState({ progress: { M001: [false, true, false, false], M002: [true, true, true, true] } })
    useStore.getState().restoreProgress(p)
    expect(useStore.getState().progress).toEqual({ M001: [true, true, true, false], M002: [true, true, true, true] })
  })
  it('rejects files that are not backups and drops odd entries', () => {
    expect(decodeBackup('nope')).toBeNull()
    expect(decodeBackup('{"progress":{}}')).toBeNull()
    expect(decodeBackup(JSON.stringify({ type: 'ml-visualized-progress', progress: { M001: [1, 2], __proto__x: [true, true, true, true], M003: [true, true, true, true] } }))).toEqual({ M003: [true, true, true, true] })
  })
})
