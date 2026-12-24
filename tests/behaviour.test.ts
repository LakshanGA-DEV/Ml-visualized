// One test per bug that was found and fixed, plus the helpers behind the interface.
import { beforeEach, describe, expect, it } from 'vitest'
import { blobs, linearish, moons, series, twoClassOverlap } from '../src/engine/datasets'
import { autoScaler } from '../src/engine/models'
import { ALGO_BY_ID, ALGOS, defaultParams, plural, runAlgo, sanitizeParams, specsFor } from '../src/engine/registry'
import { FAINT, type Params, type Pt } from '../src/engine/types'
import { addDays, CHECKS, dayKey, decodeBackup, doneCount, dueCodes, encodeBackup, nextReview, streak, topicProgress, useStore, type Backup } from '../src/store'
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
  it('step notes use proper plurals', () => {
    expect(plural('1 point(s) and 3 support vector(s) left')).toBe('1 point and 3 support vectors left')
    for (const a of ALGOS) { const t = runAlgo(a.id, undefined, {}); expect(t.headline + t.frames.map(f => f.note).join(' '), a.id).not.toMatch(/\(s\)/) }
  })
})

describe('progress', () => {
  const empty: Backup = { progress: {}, study: {}, activity: {}, notes: {}, runs: [] }
  beforeEach(() => useStore.setState({ ...empty, lastVisited: null }))
  const S = useStore.getState

  it('a passed quiz comes back after 1, 3, 7, 21 and 60 days, a failed one tomorrow', () => {
    let s = nextReview({}, 3, 3, '2026-01-01')
    const seen = [s.due]
    for (let i = 0; i < 5; i++) { s = nextReview(s, 3, 3, s.due!); seen.push(s.due) }
    expect(seen).toEqual(['2026-01-02', '2026-01-05', '2026-01-12', '2026-02-02', '2026-04-03', '2026-06-02'])
    expect(nextReview(s, 1, 3, '2026-06-02')).toMatchObject({ box: 0, due: '2026-06-03', best: 3 })
  })
  it('repeating a quiz early does not skip a level', () => {
    const s = nextReview({}, 3, 3, '2026-01-01')
    expect(nextReview(s, 3, 3, '2026-01-01')).toMatchObject({ box: 0, due: '2026-01-02' })
  })
  it('counts the days in a row and survives until midnight', () => {
    expect(streak({ '2026-03-01': 1, '2026-02-28': 2, '2026-02-27': 1, '2026-02-25': 1 }, '2026-03-01')).toBe(3)
    expect(streak({ '2026-02-28': 2, '2026-02-27': 1 }, '2026-03-01')).toBe(2)
    expect(streak({ '2026-02-27': 1 }, '2026-03-01')).toBe(0)
    expect(addDays('2026-12-31', 1)).toBe('2027-01-01')
  })
  it('records reading, watching and quizzes, and reaches 100% only when all four boxes are ticked', () => {
    S().markRead('M001'); S().markWatched(['M001']); S().finishQuiz('M001', 3, 3)
    expect(topicProgress(S().progress.M001, S().study.M001)).toMatchObject({ status: 'learning', percent: 43, auto: [true, true, true] })
    for (let i = 0; i < CHECKS.length; i++) S().toggleCheck('M001', i)
    expect(topicProgress(S().progress.M001, S().study.M001)).toMatchObject({ status: 'mastered', percent: 100 })
    expect(doneCount(S().progress)).toBe(1)
    expect(Object.values(S().activity)).toEqual([8]) // read 1, watched 1, quiz 2, four ticks
    expect(dueCodes(S().study, addDays(dayKey(), 1))).toEqual(['M001'])
  })
  it('marks reading and watching only once', () => {
    S().markRead('M002'); S().markRead('M002'); S().markWatched(['M002']); S().markWatched(['M002'])
    expect(Object.values(S().activity)).toEqual([2])
  })
  it('survives a backup round trip', () => {
    S().toggleCheck('M003', 1); S().finishQuiz('M003', 2, 3); S().setNote('M003', 'my note')
    S().addRun({ id: 'a', at: '2026-01-01', name: 'n', task: 'classify', dataset: 'd', features: 'x', folds: 5, seed: 1, rows: [{ model: 'm', settings: '-', mean: 0.9, std: 0.1 }], note: '' })
    const { progress, study, activity, notes, runs } = S(), b = decodeBackup(encodeBackup(S()))!
    useStore.setState(empty); S().restore(b)
    expect(JSON.parse(JSON.stringify([S().progress, S().study, S().activity, S().notes, S().runs]))).toEqual(JSON.parse(JSON.stringify([progress, study, activity, notes, runs])))
  })
  it('merging a backup never loses newer work', () => {
    useStore.setState({ progress: { M001: [false, true, false, false], M002: [true, true, true, true] }, notes: { M001: 'new' }, study: { M001: { read: true, best: 3, of: 3, box: 2, due: '2026-05-05' } } })
    S().restore({ ...empty, progress: { M001: [true, false, true, false] }, notes: { M001: 'old', M004: 'kept' }, study: { M001: { best: 1, of: 3, box: 0, due: '2026-01-01' } } })
    expect(S().progress).toEqual({ M001: [true, true, true, false], M002: [true, true, true, true] })
    expect(S().notes).toEqual({ M001: 'new', M004: 'kept' })
    expect(S().study.M001).toMatchObject({ read: true, best: 3, box: 2, due: '2026-05-05' })
  })
  it('reads version 1 backups, rejects other files and drops odd entries', () => {
    expect(decodeBackup(JSON.stringify({ type: 'ml-visualized-progress', version: 1, progress: { M001: [true, false, true, false] } }))).toEqual({ ...empty, progress: { M001: [true, false, true, false] } })
    expect(decodeBackup('nope')).toBeNull()
    expect(decodeBackup('{"progress":{}}')).toBeNull()
    const odd = decodeBackup(JSON.stringify({ type: 'ml-visualized-progress', progress: { M001: [1, 2], M086: [true, true, true, true], M003: [true, true, true, true] }, study: { M001: { best: 'x', due: 'soon' }, bad: {} }, activity: { today: 4, '2026-01-01': 2 }, notes: { M001: 5 }, runs: [{ id: 1 }] }))!
    expect(odd.progress).toEqual({ M003: [true, true, true, true] })
    expect(odd.study).toEqual({ M001: {} })
    expect([odd.activity, odd.notes, odd.runs]).toEqual([{ '2026-01-01': 2 }, {}, []])
  })
})
