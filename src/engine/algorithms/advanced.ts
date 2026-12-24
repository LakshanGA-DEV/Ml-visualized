import { gridWorld, linearish, moons, series } from '../datasets'
import { argmax, extent, lstsq, mean, quantile, range, rng, sampleCurve, sigmoid } from '../math'
import { binaryLabels, logisticFit, logisticProba, toXY } from '../models'
import { classLegend, fmt, pts2scene } from '../scene'
import type { Algo, GridCell, GridData, PlanePanel, Pt, XY } from '../types'

// ============ Time-series forecasting ============
export const forecast: Algo = {
  id: 'forecast',
  name: 'Time-series forecasting',
  topics: ['M076', 'M071'],
  data: 'values',
  params: [
    { key: 'method', label: 'Method', type: 'select', default: 'ar', options: [{ value: 'ma', label: 'Moving average' }, { value: 'ses', label: 'Exponential smoothing' }, { value: 'ar', label: 'Lag regression (AR with season)' }] },
    { key: 'window', label: 'Window / lag', type: 'range', min: 2, max: 14, step: 1, default: 12 },
    { key: 'alpha', label: 'Smoothing alpha', type: 'range', min: 0.05, max: 1, step: 0.05, default: 0.3 },
    { key: 'horizon', label: 'Test points (future)', type: 'range', min: 6, max: 24, step: 1, default: 12 },
  ],
  presets: [{ id: 'season', name: 'Monthly sales with season', make: s => series(60, s) }, { id: 'trend', name: 'Strong trend', make: s => series(60, s, 12, 0.3, 0.5) }],
  code: [
    "df['lag1'] = s.shift(1);  df['lag12'] = s.shift(12)",
    'train = s[:-h];  test = s[-h:]            # never shuffle time',
    'for t in test period:',
    '    y_hat[t] = forecast(s[:t])            # only past values allowed',
    'MAE = mean(|s[test] - y_hat|)',
  ],
  run(s: number[], p, rec) {
    const h = Math.max(1, Math.min(+p.horizon, Math.floor(s.length * 0.4))), cut = s.length - h // always keep 60% to learn from
    const W = p.method === 'ar' ? Math.max(1, Math.min(+p.window, cut - 3)) : Math.min(+p.window, cut)
    const yr = extent(s.map((v, i) => ({ x: i, y: v }))).y
    const pred: XY[] = []
    let w: number[] = []
    if (p.method === 'ar') {
      const rows: number[][] = [], ys: number[] = []
      for (let t = W; t < cut; t++) { rows.push([1, s[t - 1], s[t - W]]); ys.push(s[t]) }
      w = lstsq(rows, ys)
    }
    let level = s[0]
    for (let t = 1; t < cut; t++) level = +p.alpha * s[t] + (1 - +p.alpha) * level
    const scene = (): PlanePanel => ({ kind: 'plane', x: [0, s.length - 1], y: yr, xLabel: 't', yLabel: 'value', legend: [{ tone: 'c0', label: 'history' }, { tone: 'c1', label: 'future (hidden)' }, { tone: 'accent', label: 'forecast' }], rects: [{ x1: cut - 0.5, x2: s.length - 0.5, y1: yr[0], y2: yr[1], tone: 'muted', fill: true, o: 0.08 }], paths: [{ pts: s.slice(0, cut).map((v, i) => [i, v] as XY), tone: 'c0', w: 1.8 }, { pts: s.slice(cut - 1).map((v, i) => [cut - 1 + i, v] as XY), tone: 'c1', w: 1.5, dash: true }, { pts: pred.slice(), tone: 'accent', w: 2.5 }], points: pred.map(([x, v]) => ({ x, y: v, c: -1, tone: 'accent' as const, r: 3 })) })
    rec.f(() => ({ line: 2, note: `Train on the first ${cut} points; the last ${h} are the future we try to predict.${h < +p.horizon || (p.method !== 'ses' && W < +p.window) ? ' The series is short, so the test period or window was reduced to fit.' : ''}`, vars: { train: cut, test: h, ...(p.method === 'ses' ? {} : { window: W }) }, panels: [scene()] }))
    const hist = s.slice(0, cut)
    for (let t = cut; t < s.length; t++) {
      let yh = 0
      if (p.method === 'ma') yh = mean(hist.slice(-W))
      else if (p.method === 'ses') yh = level
      else yh = w[0] + w[1] * hist[hist.length - 1] + w[2] * hist[hist.length - W]
      pred.push([t, yh])
      hist.push(s[t]) // walk-forward: reveal truth after predicting
      if (p.method === 'ses') level = +p.alpha * s[t] + (1 - +p.alpha) * level
      const tt = t
      rec.f(() => ({ line: 4, note: `t = ${tt}: forecast ${fmt(yh, 2)}, actual ${fmt(s[tt], 2)} (error ${fmt(s[tt] - yh, 2)}). Then the true value is revealed for the next step.`, vars: { t: tt, forecast: fmt(yh, 2), actual: fmt(s[tt], 2) }, row: [tt, fmt(yh, 2), fmt(s[tt], 2), fmt(s[tt] - yh, 2)], panels: [scene()] }))
    }
    const mae = mean(pred.map(([t, v]) => Math.abs(s[t] - v)))
    rec.f(() => ({ line: 5, note: `Walk-forward MAE ${fmt(mae, 3)}.`, vars: { MAE: fmt(mae, 3) }, panels: [scene()] }))
    return { headline: `${p.method} forecast MAE ${fmt(mae, 3)} over ${h} steps`, metrics: { MAE: fmt(mae, 3) }, columns: ['t', 'forecast', 'actual', 'error'] }
  },
  complexity: { time: 'O(n · w)', space: 'O(n)', note: 'Each step looks back over a window of w values.', model: n => n, sizes: [], gen: () => null },
}

// ============ Recommender evaluation ============
export const reckit: Algo = {
  id: 'reckit',
  name: 'Precision@k, recall@k, NDCG',
  topics: ['M077', 'M065'],
  data: 'none',
  params: [
    { key: 'k', label: 'k', type: 'range', min: 1, max: 10, step: 1, default: 5 },
    { key: 'recs', label: 'Ranked list', type: 'text', default: 'Dune, Inception, Up, Coco, Jaws, Alien, Heat, Rocky, Shrek, Brave' },
    { key: 'rel', label: 'Movies the user liked', type: 'text', default: 'Inception, Coco, Alien, Brave' },
  ],
  presets: [{ id: 'm', name: 'Movie recommendations', make: () => null }],
  code: [
    'hits = [item in relevant for item in recs[:k]]',
    'precision@k = sum(hits) / k',
    'recall@k = sum(hits) / len(relevant)',
    'DCG = Σ hits[i] / log2(i + 2);  NDCG = DCG / ideal DCG    # rewards early hits',
  ],
  run(_d, p, rec) {
    // case does not matter, and a repeated recommendation only counts once
    const list = (v: unknown) => { const seen = new Set<string>(); return String(v).split(',').map(s => s.trim()).filter(s => s && !seen.has(s.toLowerCase()) && seen.add(s.toLowerCase())) }
    const recs = list(p.recs), liked = new Set(list(p.rel).map(s => s.toLowerCase())), rel = { size: liked.size, has: (s: string) => liked.has(s.toLowerCase()) }
    const k = Math.min(+p.k, recs.length)
    if (!k || !rel.size) {
      rec.f(() => ({ line: 1, note: 'Add at least one recommended item and one item the user liked to compute ranking metrics.', panels: [] }))
      return { headline: 'Need a ranked list and at least one relevant item' }
    }
    let hits = 0, dcg = 0
    const idcg = range(Math.min(k, rel.size)).reduce((s, i) => s + 1 / Math.log2(i + 2), 0)
    recs.slice(0, k).forEach((it, i) => {
      const h = rel.has(it) ? 1 : 0
      hits += h; dcg += h / Math.log2(i + 2)
      const hh = hits, dd = dcg
      rec.f(() => ({ line: h ? 4 : 1, note: `Rank ${i + 1}: ${it} is ${h ? `relevant (+${fmt(1 / Math.log2(i + 2), 3)} DCG)` : 'not relevant'}.`, vars: { rank: i + 1, item: it, hits: hh, DCG: fmt(dd, 3) }, row: [i + 1, it, h ? 'hit' : '', fmt(dd, 3)], panels: [{ kind: 'table', title: 'Ranked list', columns: ['rank', 'item', 'relevant?'], rows: recs.map((r2, j) => [j + 1, r2, rel.has(r2) ? 'yes' : '']), hiRows: [i] }] }))
    })
    const P = hits / k, R = hits / Math.max(1, rel.size), N = idcg ? dcg / idcg : 0
    rec.f(() => ({ line: 4, note: `precision@${k} = ${fmt(P)}, recall@${k} = ${fmt(R)}, NDCG@${k} = ${fmt(N)}.`, panels: [{ kind: 'bars', title: `Ranking metrics at k = ${k}`, domain: [0, 1], items: [{ label: `P@${k}`, value: P, tone: 'c0' }, { label: `R@${k}`, value: R, tone: 'c1' }, { label: `NDCG@${k}`, value: N, tone: 'c2' }] }] }))
    return { headline: `P@${k} ${fmt(P)} · R@${k} ${fmt(R)} · NDCG@${k} ${fmt(N)}`, columns: ['rank', 'item', 'hit', 'running DCG'] }
  },
  complexity: { time: 'O(k)', space: 'O(|relevant|)', note: '', model: n => n, sizes: [], gen: () => null },
}

// ============ Concept drift: KS test ============
export function driftData(n: number, shift: number) {
  const g = rng(11)
  return { a: range(n).map(() => g.normal()).sort((x, y) => x - y), b: range(n).map(() => g.normal() + shift).sort((x, y) => x - y) }
}
export const drift: Algo = {
  id: 'drift',
  name: 'Data drift: KS test',
  topics: ['M078'],
  data: 'none',
  params: [{ key: 'shift', label: 'Mean shift in new data', type: 'range', min: 0, max: 2, step: 0.1, default: 0.6 }, { key: 'n', label: 'Samples each', type: 'range', min: 20, max: 300, step: 10, default: 120 }],
  presets: [{ id: 'd', name: 'Reference vs production feature', make: () => null }],
  code: [
    'ref = feature in training data;  new = feature in production',
    'F_ref, F_new = empirical CDFs',
    'D = max_x |F_ref(x) - F_new(x)|          # KS statistic',
    'p ≈ Q_KS(D * sqrt(n*m / (n+m)))           # small p → drift',
  ],
  run(_d, p, rec) {
    const n = +p.n, { a, b } = driftData(n, +p.shift)
    const ecdf = (s: number[], x: number) => { let lo = 0, hi = s.length; while (lo < hi) { const m = (lo + hi) >> 1; if (s[m] <= x) lo = m + 1; else hi = m } return lo / s.length }
    const xs = [...a, ...b].sort((x, y) => x - y)
    let D = 0, at = 0
    xs.forEach(x => { const d = Math.abs(ecdf(a, x) - ecdf(b, x)); if (d > D) { D = d; at = x } })
    const ex: XY = [xs[0], xs[xs.length - 1]]
    const curve = (s: number[]) => xs.map(x => [x, ecdf(s, x)] as XY)
    rec.f(() => ({ line: 2, note: 'Empirical CDFs: the share of values at or below each x.', panels: [{ kind: 'plane', x: ex, y: [0, 1], xLabel: 'feature value', yLabel: 'cumulative share', legend: [{ tone: 'c0', label: 'reference' }, { tone: 'c1', label: 'new' }], paths: [{ pts: curve(a), tone: 'c0', w: 2 }, { pts: curve(b), tone: 'c1', w: 2 }] }] }))
    const ne = (n * n) / (2 * n), lam = (Math.sqrt(ne) + 0.12 + 0.11 / Math.sqrt(ne)) * D
    let pv = 0
    for (let j = 1; j < 100; j++) pv += 2 * (-1) ** (j - 1) * Math.exp(-2 * j * j * lam * lam)
    pv = Math.max(0, Math.min(1, pv))
    rec.f(() => ({ line: 3, note: `Largest vertical gap D = ${fmt(D, 3)} at x = ${fmt(at, 2)}. p-value ≈ ${fmt(pv, 4)}: ${pv < 0.05 ? 'drift detected, consider retraining.' : 'no significant drift.'}`, vars: { D: fmt(D, 3), 'p-value': fmt(pv, 4) }, row: ['KS D', fmt(D, 3)], panels: [{ kind: 'plane', x: ex, y: [0, 1], xLabel: 'feature value', yLabel: 'cumulative share', legend: [{ tone: 'c0', label: 'reference' }, { tone: 'c1', label: 'new' }], paths: [{ pts: curve(a), tone: 'c0', w: 2 }, { pts: curve(b), tone: 'c1', w: 2 }], lines: [{ x1: at, y1: ecdf(a, at), x2: at, y2: ecdf(b, at), tone: 'accent', w: 3 }] }] }))
    return { headline: `KS D = ${fmt(D, 3)}, p ≈ ${fmt(pv, 4)}${pv < 0.05 ? ' (drift)' : ''}`, metrics: { D: fmt(D, 3), p: fmt(pv, 4) }, columns: ['statistic', 'value'] }
  },
  complexity: { time: 'O((n + m) log(n + m))', space: 'O(n + m)', note: 'Two sorts and a merge.', model: n => n * Math.log2(n), sizes: [], gen: () => null },
}

// ============ Active learning ============
export const active: Algo = {
  id: 'active',
  name: 'Active learning: uncertainty sampling',
  topics: ['M079'],
  data: 'labeled',
  params: [{ key: 'queries', label: 'Labels to request', type: 'range', min: 3, max: 30, step: 1, default: 15 }, { key: 'strategy', label: 'Strategy', type: 'select', default: 'uncertain', options: [{ value: 'uncertain', label: 'Most uncertain' }, { value: 'random', label: 'Random (baseline)' }] }],
  presets: [{ id: 'moons', name: 'Moons pool', make: s => moons(100, s, 0.15) }],
  code: [
    'labelled = 2 seed points;  pool = everything else (labels hidden)',
    'for q in range(queries):',
    '    model.fit(X[labelled], y[labelled])',
    '    i = argmin |predict_proba(X[pool]) - 0.5|   # closest to the boundary',
    '    ask the human for y[i]; move i to labelled',
  ],
  run(pts: Pt[], p, rec) {
    const X = toXY(pts), { y, note: classNote } = binaryLabels(pts), e = extent(pts), g = rng(5)
    if (y.indexOf(0) < 0 || y.indexOf(1) < 0) {
      rec.f(() => ({ line: 1, note: 'Active learning here needs at least two classes in the pool. Add points of a second class.', panels: [{ kind: 'plane', x: e.x, y: e.y, points: pts2scene(pts) }] }))
      return { headline: 'Need two classes to start' }
    }
    const lab = [y.indexOf(0), y.indexOf(1)]
    const Q = Math.min(+p.queries, pts.length - 2)
    for (let q = 0; q < Q; q++) {
      const w = logisticFit(lab.map(i => [X[i][0], X[i][1], X[i][0] * X[i][1]]), lab.map(i => y[i]))
      const pr = (x: number[]) => logisticProba(w, [x[0], x[1], x[0] * x[1]])
      const pool = range(pts.length).filter(i => !lab.includes(i))
      const pick = p.strategy === 'random' ? pool[g.int(pool.length)] : pool.reduce((b, i) => (Math.abs(pr(X[i]) - 0.5) < Math.abs(pr(X[b]) - 0.5) ? i : b), pool[0])
      const acc = mean(X.map((x, i) => ((pr(x) >= 0.5 ? 1 : 0) === y[i] ? 1 : 0)))
      const L = lab.slice(), qq = q
      rec.f(() => ({ line: 4, note: `Query ${qq + 1}: ask for the label of point ${pick} (p = ${fmt(pr(X[pick]), 2)}). Accuracy on the full pool: ${fmt(acc * 100, 1)}% with ${L.length} labels.${qq === 0 ? classNote : ''}`, vars: { labels: L.length, picked: pick, 'p(picked)': fmt(pr(X[pick]), 2) }, row: [L.length, `${fmt(acc * 100, 1)}%`], panels: [{ kind: 'plane', x: e.x, y: e.y, legend: classLegend(2), region: { nx: 30, ny: 22, cells: range(30 * 22).map(k => { const i = k % 30, j = Math.floor(k / 30); return pr([e.x[0] + ((i + 0.5) / 30) * (e.x[1] - e.x[0]), e.y[0] + ((j + 0.5) / 22) * (e.y[1] - e.y[0])]) >= 0.5 ? 1 : 0 }), o: 0.14 }, points: pts.map((pt, i) => ({ x: pt.x, y: pt.y, c: L.includes(i) ? y[i] : -1, o: L.includes(i) ? 1 : 0.3, r: L.includes(i) ? 5 : 3.5, ring: i === pick ? 'accent' : undefined })) }] }))
      lab.push(pick)
    }
    const wf = logisticFit(lab.map(i => [X[i][0], X[i][1], X[i][0] * X[i][1]]), lab.map(i => y[i]))
    const final = mean(X.map((x, i) => ((logisticProba(wf, [x[0], x[1], x[0] * x[1]]) >= 0.5 ? 1 : 0) === y[i] ? 1 : 0)))
    rec.f(() => ({ line: 3, note: `Final fit on ${lab.length} labels: ${fmt(final * 100, 1)}% of the pool is right. Switch the strategy to compare with random picks.`, row: [lab.length, `${fmt(final * 100, 1)}%`], panels: [] }))
    return { headline: `${lab.length} labels with ${p.strategy} sampling: ${fmt(final * 100, 1)}% pool accuracy`, metrics: { labels: lab.length, accuracy: `${fmt(final * 100, 1)}%` }, columns: ['labels used', 'pool accuracy'] }
  },
  complexity: { time: 'O(queries · (fit + n))', space: 'O(n)', note: 'Retrains after every new label.', model: n => n, sizes: [], gen: () => null },
}

// ============ Bayesian knowledge tracing ============
export const bkt: Algo = {
  id: 'bkt',
  name: 'Bayesian knowledge tracing',
  topics: ['M080'],
  data: 'none',
  params: [
    { key: 'answers', label: 'Answers (1 = right, 0 = wrong)', type: 'text', default: '0,1,0,1,1,1,0,1,1,1' },
    { key: 'pL0', label: 'P(known) at start', type: 'range', min: 0.05, max: 0.9, step: 0.05, default: 0.2 },
    { key: 'pT', label: 'P(learn per step)', type: 'range', min: 0.01, max: 0.5, step: 0.01, default: 0.15 },
    { key: 'pG', label: 'P(guess)', type: 'range', min: 0.05, max: 0.4, step: 0.05, default: 0.2 },
    { key: 'pS', label: 'P(slip)', type: 'range', min: 0.05, max: 0.4, step: 0.05, default: 0.1 },
  ],
  presets: [{ id: 'a', name: 'A student practising one skill', make: () => null }],
  code: [
    'P = P(L0)',
    'for answer in answers:',
    '    if correct: P_post = P(1-S) / (P(1-S) + (1-P)G)',
    '    else:       P_post = P·S / (P·S + (1-P)(1-G))',
    '    P = P_post + (1 - P_post) · T        # chance to learn this step',
  ],
  run(_d, p, rec) {
    const ans = (String(p.answers).match(/[01]/g) ?? []).map(Number)
    if (!ans.length) {
      rec.f(() => ({ line: 1, note: 'Enter the answers as 1 (right) and 0 (wrong), for example 0,1,1.', panels: [] }))
      return { headline: 'Enter at least one answer' }
    }
    let P = +p.pL0
    const G = +p.pG, S = +p.pS, T = +p.pT
    const hist: XY[] = [[0, P]]
    ans.forEach((a, i) => {
      const post = a ? (P * (1 - S)) / (P * (1 - S) + (1 - P) * G) : (P * S) / (P * S + (1 - P) * (1 - G))
      const next = post + (1 - post) * T
      hist.push([i + 1, next])
      const h = hist.slice(), Pp = P
      rec.f(() => ({ line: a ? 3 : 4, note: `Answer ${i + 1} is ${a ? 'right' : 'wrong'}: belief ${fmt(Pp)} → ${fmt(post)} after evidence → ${fmt(next)} after the learning chance.`, vars: { step: i + 1, answer: a, 'P before': fmt(Pp), 'P posterior': fmt(post), 'P next': fmt(next) }, row: [i + 1, a, fmt(post), fmt(next)], panels: [{ kind: 'plane', title: 'P(skill known)', x: [0, ans.length], y: [0, 1], xLabel: 'attempt', yLabel: 'P(known)', lines: [{ x1: 0, y1: 0.95, x2: ans.length, y2: 0.95, tone: 'good', dash: true }], paths: [{ pts: h, tone: 'accent', w: 2.5 }], points: h.slice(1).map(([x, v], k) => ({ x, y: v, c: -1, tone: ans[k] ? 'good' as const : 'bad' as const, r: 5 })) }] }))
      P = next
    })
    return { headline: `P(known) ends at ${fmt(P)}${P >= 0.95 ? ' (mastered)' : ''}`, metrics: { 'P(known)': fmt(P) }, columns: ['attempt', 'correct', 'posterior', 'after learning'] }
  },
  complexity: { time: 'O(answers)', space: 'O(1)', note: 'Constant work per answer.', model: n => n, sizes: [], gen: () => null },
}

// ============ Grid-world helpers ============
const ACTS: { a: 'U' | 'D' | 'L' | 'R'; dr: number; dc: number }[] = [{ a: 'U', dr: -1, dc: 0 }, { a: 'D', dr: 1, dc: 0 }, { a: 'L', dr: 0, dc: -1 }, { a: 'R', dr: 0, dc: 1 }]
function gridHelpers(G: GridData) {
  const key = (r0: number, c: number) => r0 * G.cols + c
  const isWall = (r0: number, c: number) => G.walls.some(w => w[0] === r0 && w[1] === c)
  const isPit = (r0: number, c: number) => G.pits.some(w => w[0] === r0 && w[1] === c)
  const isGoal = (r0: number, c: number) => G.goal[0] === r0 && G.goal[1] === c
  const terminal = (r0: number, c: number) => isGoal(r0, c) || isPit(r0, c)
  const move = (r0: number, c: number, k: number): XY => { const nr = r0 + ACTS[k].dr, nc = c + ACTS[k].dc; return nr < 0 || nc < 0 || nr >= G.rows || nc >= G.cols || isWall(nr, nc) ? [r0, c] : [nr, nc] }
  const reward = (r0: number, c: number) => (isGoal(r0, c) ? 1 : isPit(r0, c) ? -1 : -0.04)
  const cells = (V: number[], pol?: (number | null)[]): GridCell[] => range(G.rows * G.cols).map(i => { const r0 = Math.floor(i / G.cols), c = i % G.cols; return { kind: isWall(r0, c) ? 'wall' : isGoal(r0, c) ? 'goal' : isPit(r0, c) ? 'pit' : G.start[0] === r0 && G.start[1] === c ? 'start' : undefined, v: isWall(r0, c) ? undefined : V[i], arrow: pol && pol[i] !== null && pol[i] !== undefined && !terminal(r0, c) && !isWall(r0, c) ? ACTS[pol[i] as number].a : null } })
  return { key, isWall, terminal, move, reward, cells }
}

export const valueiter: Algo = {
  id: 'valueiter',
  name: 'MDP value iteration',
  topics: ['M081', 'M007'],
  data: 'grid',
  params: [{ key: 'gamma', label: 'Discount γ', type: 'range', min: 0.5, max: 0.99, step: 0.01, default: 0.9 }, { key: 'noise', label: 'Slip probability', type: 'range', min: 0, max: 0.4, step: 0.05, default: 0.2 }, { key: 'iters', label: 'Sweeps', type: 'range', min: 1, max: 40, step: 1, default: 20 }],
  presets: [{ id: 'g', name: '4×5 grid world', make: () => gridWorld() }],
  code: [
    'V = zeros(states)',
    'for sweep in range(sweeps):',
    '    for s in states:',
    "        V[s] = max_a Σ_s' P(s'|s,a) · [R(s') + γ · V(s')]",
    "policy[s] = argmax_a Σ_s' P(s'|s,a) · [R(s') + γ · V(s')]",
  ],
  run(G: GridData, p, rec) {
    const H = gridHelpers(G), N = G.rows * G.cols, gm = +p.gamma, slip = +p.noise
    let V = new Array(N).fill(0)
    const q = (r0: number, c: number, k: number, Vv: number[]) => {
      const outs: [number, number][] = [[k, 1 - slip], [k < 2 ? 2 : 0, slip / 2], [k < 2 ? 3 : 1, slip / 2]]
      return outs.reduce((s, [a, pr]) => { const [nr, nc] = H.move(r0, c, a); return s + pr * (H.reward(nr, nc) + (H.terminal(nr, nc) ? 0 : gm * Vv[H.key(nr, nc)])) }, 0)
    }
    const policy = (Vv: number[]) => range(N).map(i => { const r0 = Math.floor(i / G.cols), c = i % G.cols; return H.isWall(r0, c) || H.terminal(r0, c) ? null : argmax(range(4).map(k => q(r0, c, k, Vv))) })
    rec.f(() => ({ line: 1, note: 'All values start at 0. Goal pays +1, pit −1, every step costs 0.04.', panels: [{ kind: 'grid', rows: G.rows, cols: G.cols, cells: H.cells(V), domain: [-1, 1] }] }))
    for (let sw = 0; sw < +p.iters; sw++) {
      const nv = V.slice()
      let delta = 0
      for (let i = 0; i < N; i++) { const r0 = Math.floor(i / G.cols), c = i % G.cols; if (H.isWall(r0, c) || H.terminal(r0, c)) continue; nv[i] = Math.max(...range(4).map(k => q(r0, c, k, V))); delta = Math.max(delta, Math.abs(nv[i] - V[i])) }
      V = nv
      const VV = V.slice(), ss = sw
      rec.f(() => ({ line: 4, note: `Sweep ${ss + 1}: value spreads one step further from the goal. Largest change ${fmt(delta, 4)}.`, vars: { sweep: ss + 1, delta: fmt(delta, 4), 'V(start)': fmt(VV[H.key(G.start[0], G.start[1])], 3) }, row: [ss + 1, fmt(delta, 4), fmt(VV[H.key(G.start[0], G.start[1])], 3)], panels: [{ kind: 'grid', rows: G.rows, cols: G.cols, cells: H.cells(VV, policy(VV)), domain: [-1, 1] }] }))
      if (delta < 1e-4) break
    }
    rec.f(() => ({ line: 5, note: 'The arrows are the greedy policy: from every cell, step toward the highest expected value.', panels: [{ kind: 'grid', rows: G.rows, cols: G.cols, cells: H.cells(V, policy(V)), domain: [-1, 1], agent: G.start }] }))
    return { headline: `V(start) = ${fmt(V[H.key(G.start[0], G.start[1])], 3)}`, columns: ['sweep', 'max change', 'V(start)'] }
  },
  complexity: { time: 'O(sweeps · |S| · |A| · |S′|)', space: 'O(|S|)', note: 'Needs the full transition model.', model: n => n, sizes: [], gen: () => null },
}

export const qlearn: Algo = {
  id: 'qlearn',
  name: 'Q-learning',
  topics: ['M082', 'M007', 'M002'],
  data: 'grid',
  params: [
    { key: 'episodes', label: 'Episodes', type: 'range', min: 10, max: 600, step: 10, default: 200 },
    { key: 'alpha', label: 'Learning rate α', type: 'range', min: 0.05, max: 1, step: 0.05, default: 0.5 },
    { key: 'gamma', label: 'Discount γ', type: 'range', min: 0.5, max: 0.99, step: 0.01, default: 0.9 },
    { key: 'eps', label: 'Exploration ε', type: 'range', min: 0, max: 0.5, step: 0.05, default: 0.2 },
  ],
  presets: [{ id: 'g', name: '4×5 grid world', make: () => gridWorld() }],
  code: [
    'Q = zeros(states, actions)',
    'for episode in range(episodes):',
    '    s = start',
    '    while not done:',
    '        a = random if rand() < eps else argmax Q[s]',
    '        s2, r, done = env.step(a)',
    '        Q[s, a] += alpha * (r + gamma * max Q[s2] - Q[s, a])',
    '        s = s2',
  ],
  run(G: GridData, p, rec) {
    const H = gridHelpers(G), N = G.rows * G.cols, g = rng(1)
    const Q = range(N).map(() => [0, 0, 0, 0])
    const V = () => Q.map(row => Math.max(...row))
    const pol = () => Q.map(row => (row.every(v => v === 0) ? null : argmax(row)))
    const rewards: XY[] = []
    const E = +p.episodes
    for (let ep = 0; ep < E; ep++) {
      let [r0, c] = G.start, total = 0, steps = 0
      const showSteps = ep === 0 || ep === E - 1
      while (!H.terminal(r0, c) && steps < 60) {
        const s = H.key(r0, c)
        const a = g.next() < +p.eps ? g.int(4) : argmax(Q[s].map(v => v + g.next() * 1e-6))
        const [nr, nc] = H.move(r0, c, a), rw = H.reward(nr, nc), s2 = H.key(nr, nc)
        const target = rw + (H.terminal(nr, nc) ? 0 : +p.gamma * Math.max(...Q[s2]))
        const old = Q[s][a]
        Q[s][a] += +p.alpha * (target - old)
        total += rw; steps++
        if (showSteps && steps <= 25) { const rr = r0, cc = c, nq = Q[s][a], VV = V(), PP = pol(); rec.f(() => ({ line: 7, note: `Episode ${ep + 1}, step ${steps}: at (${rr},${cc}) took ${ACTS[a].a}, reward ${rw}. Q updated ${fmt(old, 3)} → ${fmt(nq, 3)}.`, vars: { episode: ep + 1, s: `(${rr},${cc})`, a: ACTS[a].a, r: rw, target: fmt(target, 3), 'Q[s,a]': fmt(nq, 3) }, panels: [{ kind: 'grid', rows: G.rows, cols: G.cols, cells: H.cells(VV, PP), domain: [-1, 1], agent: [nr, nc] }] })) }
        r0 = nr; c = nc
      }
      rewards.push([ep + 1, total])
      if (ep % Math.max(1, Math.floor(E / 25)) === 0 || ep === E - 1) { const VV = V(), PP = pol(), rw2 = rewards.slice(), ee = ep, st = steps; rec.f(() => ({ line: 2, note: `After episode ${ee + 1}: return ${fmt(total, 2)} in ${st} steps. Arrows show the greedy action in each cell.`, vars: { episode: ee + 1, return: fmt(total, 2), steps: st }, row: [ee + 1, st, fmt(total, 2)], panels: [{ kind: 'grid', rows: G.rows, cols: G.cols, cells: H.cells(VV, PP), domain: [-1, 1] }, { kind: 'plane', title: 'Return per episode', x: [0, E], y: [-3, 1.2], xLabel: 'episode', yLabel: 'total reward', paths: [{ pts: rw2.map(([x, v]) => [x, Math.max(-3, v)] as XY), tone: 'accent', w: 1.5 }] }] })) }
    }
    const last = mean(rewards.slice(-20).map(r2 => r2[1]))
    return { headline: `Average return over the last 20 episodes: ${fmt(last, 3)}`, columns: ['episode', 'steps', 'return'] }
  },
  complexity: { time: 'O(episodes · steps)', space: 'O(|S| · |A|)', note: 'Model-free: learns from experience, no transition table needed.', model: n => n, sizes: [], gen: () => null },
}

// ============ Causal inference ============
export const causal: Algo = {
  id: 'causal',
  name: 'Causal effect with a confounder',
  topics: ['M083'],
  data: 'none',
  params: [{ key: 'effect', label: 'True treatment effect', type: 'range', min: -2, max: 3, step: 0.25, default: 1 }, { key: 'conf', label: 'Confounding strength', type: 'range', min: 0, max: 3, step: 0.25, default: 2 }, { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 4 }],
  presets: [{ id: 'c', name: 'Tutoring (T), prior grade (Z), exam score (Y)', make: () => null }],
  code: [
    'naive_ATE = mean(Y | T=1) - mean(Y | T=0)        # biased if Z drives both',
    'for each stratum z of the confounder Z:',
    '    effect[z] = mean(Y | T=1, z) - mean(Y | T=0, z)',
    'adjusted_ATE = Σ_z P(z) · effect[z]              # backdoor adjustment',
  ],
  run(_d, p, rec) {
    const g = rng(+p.seed), n = 400
    const Z = range(n).map(() => (g.next() < 0.5 ? 1 : 0))
    const T = Z.map(z => (g.next() < sigmoid(-1 + +p.conf * z * 1.2) ? 1 : 0))
    const Y = Z.map((z, i) => 5 + +p.effect * T[i] - +p.conf * 1.5 * z + g.normal())
    const m = (f: (i: number) => boolean) => mean(range(n).filter(f).map(i => Y[i]))
    const naive = m(i => T[i] === 1) - m(i => T[i] === 0)
    rec.f(() => ({ line: 1, note: `Naive difference ${fmt(naive, 3)}. Students with weak prior grades (Z = 1) get tutored more and also score lower, which hides the real effect.`, vars: { naive: fmt(naive, 3), truth: +p.effect }, row: ['naive', fmt(naive, 3)], panels: [{ kind: 'bars', title: 'Mean exam score', items: [{ label: 'not tutored', value: m(i => T[i] === 0), tone: 'c0' }, { label: 'tutored', value: m(i => T[i] === 1), tone: 'c1' }] }] }))
    let adj = 0
    ;[0, 1].forEach(z => {
      const eff = m(i => Z[i] === z && T[i] === 1) - m(i => Z[i] === z && T[i] === 0), pz = Z.filter(v => v === z).length / n
      adj += pz * eff
      rec.f(() => ({ line: 3, note: `Within Z = ${z} (${fmt(pz * 100, 0)}% of students): tutoring adds ${fmt(eff, 3)} points.`, vars: { z, 'P(z)': fmt(pz, 2), effect: fmt(eff, 3) }, row: [`stratum Z=${z}`, fmt(eff, 3)], panels: [{ kind: 'bars', title: `Mean score within Z = ${z}`, items: [{ label: 'not tutored', value: m(i => Z[i] === z && T[i] === 0), tone: 'c0' }, { label: 'tutored', value: m(i => Z[i] === z && T[i] === 1), tone: 'c1' }] }] }))
    })
    rec.f(() => ({ line: 4, note: `Adjusted ATE ${fmt(adj, 3)} vs true effect ${p.effect}. Adjustment only works if Z is the only confounder and you measured it.`, row: ['adjusted', fmt(adj, 3)], panels: [{ kind: 'bars', title: 'Estimated effect of tutoring', items: [{ label: 'naive', value: naive, tone: 'bad' }, { label: 'adjusted', value: adj, tone: 'good' }, { label: 'truth', value: +p.effect, tone: 'muted' }] }] }))
    return { headline: `Naive ${fmt(naive, 3)} → adjusted ${fmt(adj, 3)} (truth ${p.effect})`, columns: ['estimate', 'value'] }
  },
  complexity: { time: 'O(n)', space: 'O(n)', note: '', model: n => n, sizes: [], gen: () => null },
}

// ============ Uncertainty via bootstrap ============
export const uncert: Algo = {
  id: 'uncert',
  name: 'Prediction uncertainty (bootstrap)',
  topics: ['M084'],
  data: 'points',
  params: [{ key: 'B', label: 'Bootstrap models', type: 'range', min: 5, max: 80, step: 5, default: 40 }],
  presets: [{ id: 'few', name: '12 noisy points', make: s => linearish(12, s, 1.2, 1, 1.6) }, { id: 'many', name: '60 noisy points', make: s => linearish(60, s, 1.2, 1, 1.6) }],
  code: [
    'for b in range(B):',
    '    idx = bootstrap sample;  models[b] = fit(X[idx], y[idx])',
    'preds = [m.predict(x_grid) for m in models]',
    'band = percentile(preds, [5, 95], axis=0)   # wider = less certain',
  ],
  run(pts: Pt[], p, rec) {
    const g = rng(2), e = extent(pts), n = pts.length
    const ext: XY = [e.x[0] - (e.x[1] - e.x[0]) * 0.4, e.x[1] + (e.x[1] - e.x[0]) * 0.4]
    const fits: number[][] = []
    for (let b = 0; b < +p.B; b++) {
      const idx = range(n).map(() => g.int(n))
      fits.push(lstsq(idx.map(i => [1, pts[i].x]), idx.map(i => pts[i].y)))
      const F = fits.slice(), bb = b
      if (b < 8 || b % 5 === 0 || b === +p.B - 1) rec.f(() => ({ line: 2, note: `Model ${bb + 1} fitted on a resample. Each line is a plausible model given the data.`, vars: { models: bb + 1 }, panels: [{ kind: 'plane', x: ext, y: e.y, paths: F.map(w => ({ pts: [[ext[0], w[0] + w[1] * ext[0]], [ext[1], w[0] + w[1] * ext[1]]] as XY[], tone: 'c0' as const, w: 1, o: 0.35 })), points: pts2scene(pts, () => ({ c: -1, tone: 'ink' })) }] }))
    }
    const band = (x: number) => { const v = fits.map(w => w[0] + w[1] * x); return [quantile(v, 0.05), quantile(v, 0.95)] }
    const lo = sampleCurve(ext, x => band(x)[0], 60), hi = sampleCurve(ext, x => band(x)[1], 60)
    const mid = (e.x[0] + e.x[1]) / 2, wMid = band(mid)[1] - band(mid)[0], wEdge = band(ext[1])[1] - band(ext[1])[0]
    rec.f(() => ({ line: 4, note: `90% band: width ${fmt(wMid, 2)} in the middle of the data, ${fmt(wEdge, 2)} when extrapolating. Uncertainty grows away from the data.`, row: ['middle', fmt(wMid, 2)], panels: [{ kind: 'plane', x: ext, y: e.y, rects: [{ x1: e.x[0], x2: e.x[1], y1: e.y[0], y2: e.y[1], tone: 'muted', o: 0.05, fill: true }], paths: [{ pts: [...hi, ...lo.slice().reverse()], tone: 'accent', fill: true, o: 0.2, w: 0 }, { pts: sampleCurve(ext, x => mean(fits.map(w => w[0] + w[1] * x)), 2), tone: 'accent', w: 2.5 }], points: pts2scene(pts, () => ({ c: -1, tone: 'ink' })) }] }))
    return { headline: `90% band width ${fmt(wMid, 2)} inside the data vs ${fmt(wEdge, 2)} outside`, columns: ['where', 'band width'] }
  },
  complexity: { time: 'O(B · cost(fit))', space: 'O(B)', note: '', model: n => n, sizes: [], gen: () => null },
}

// ============ Fairness ============
export const fairness: Algo = {
  id: 'fairness',
  name: 'Fairness across groups',
  topics: ['M085'],
  data: 'none',
  params: [{ key: 'thrA', label: 'Threshold group A', type: 'range', min: 0.1, max: 0.9, step: 0.05, default: 0.5 }, { key: 'thrB', label: 'Threshold group B', type: 'range', min: 0.1, max: 0.9, step: 0.05, default: 0.5 }, { key: 'bias', label: 'Score shift against B', type: 'range', min: 0, max: 1.5, step: 0.1, default: 0.6 }],
  presets: [{ id: 'f', name: 'Loan approvals, two groups', make: () => null }],
  code: [
    'for g in groups:',
    '    approve = score >= threshold[g]',
    '    TPR[g] = recall among qualified;  rate[g] = approval rate',
    'equal opportunity: TPR gap ≈ 0;  demographic parity: rate gap ≈ 0',
  ],
  run(_d, p, rec) {
    const g = rng(9), n = 300
    const rows = range(n).map(i => { const grp = i % 2, ok = g.next() < 0.5 ? 1 : 0; const score = sigmoid((ok ? 1 : -1) * 1.2 + g.normal() * 0.9 - (grp ? +p.bias : 0)); return { grp, ok, score } })
    const stat = (grp: number, thr: number) => { const R = rows.filter(r2 => r2.grp === grp), Q = R.filter(r2 => r2.ok); return { tpr: mean(Q.map(r2 => (r2.score >= thr ? 1 : 0))), rate: mean(R.map(r2 => (r2.score >= thr ? 1 : 0))), acc: mean(R.map(r2 => ((r2.score >= thr ? 1 : 0) === r2.ok ? 1 : 0))) } }
    const A = stat(0, +p.thrA), B = stat(1, +p.thrB)
    rec.f(() => ({ line: 1, note: 'Same share of qualified applicants in both groups, but the model scores group B lower (a biased feature).', panels: [{ kind: 'plane', title: 'Scores of qualified applicants', x: [0, 1], y: [-0.5, 1.5], xLabel: 'score', legend: [{ tone: 'c0', label: 'group A' }, { tone: 'c1', label: 'group B' }], lines: [{ x1: +p.thrA, y1: -0.5, x2: +p.thrA, y2: 0.5, tone: 'c0', dash: true, w: 2 }, { x1: +p.thrB, y1: 0.5, x2: +p.thrB, y2: 1.5, tone: 'c1', dash: true, w: 2 }], points: rows.filter(r2 => r2.ok).map((r2, k) => ({ x: r2.score, y: r2.grp + (((k * 37) % 100) / 100 - 0.5) * 0.7, c: r2.grp, r: 3 })) }] }))
    rec.f(() => ({ line: 3, note: `TPR (qualified who get approved): A ${fmt(A.tpr)}, B ${fmt(B.tpr)}. Approval rate: A ${fmt(A.rate)}, B ${fmt(B.rate)}.`, row: ['group A', fmt(A.acc), fmt(A.tpr), fmt(A.rate)], panels: [] }))
    rec.f(() => ({ line: 4, note: `Equal-opportunity gap ${fmt(Math.abs(A.tpr - B.tpr))}; parity gap ${fmt(Math.abs(A.rate - B.rate))}. Move group B's threshold to see the trade-off.`, row: ['group B', fmt(B.acc), fmt(B.tpr), fmt(B.rate)], panels: [{ kind: 'bars', title: 'Per-group metrics (A, B)', domain: [0, 1], items: [{ label: 'acc A', value: A.acc, tone: 'c0' }, { label: 'acc B', value: B.acc, tone: 'c1' }, { label: 'TPR A', value: A.tpr, tone: 'c0' }, { label: 'TPR B', value: B.tpr, tone: 'c1' }, { label: 'rate A', value: A.rate, tone: 'c0' }, { label: 'rate B', value: B.rate, tone: 'c1' }] }] }))
    return { headline: `TPR gap ${fmt(Math.abs(A.tpr - B.tpr))}, approval-rate gap ${fmt(Math.abs(A.rate - B.rate))}`, columns: ['group', 'accuracy', 'TPR', 'approval rate'] }
  },
  complexity: { time: 'O(n)', space: 'O(groups)', note: '', model: n => n, sizes: [], gen: () => null },
}

