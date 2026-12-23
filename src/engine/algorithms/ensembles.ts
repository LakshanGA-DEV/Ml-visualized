import { moons, twoClassOverlap } from '../datasets'
import { argmax, extent, mean, range, regionGrid, rng, solve, std } from '../math'
import { binaryLabels, buildTree, labels, nClassesOf, predictTree, toXY } from '../models'
import { classLegend, fmt } from '../scene'
import type { Algo, Pt, XY } from '../types'

// ============ AdaBoost with stumps ============
export const adaboost: Algo = {
  id: 'adaboost',
  name: 'AdaBoost (boosting intuition)',
  topics: ['M050'],
  data: 'labeled',
  params: [{ key: 'rounds', label: 'n_estimators', type: 'range', min: 1, max: 40, step: 1, default: 12 }],
  presets: [{ id: 'moons', name: 'Moons', make: s => moons(50, s, 0.15) }, { id: 'ov', name: 'Overlapping classes', make: s => twoClassOverlap(50, s) }],
  code: [
    'w = ones(n) / n                          # sample weights',
    'for m in range(n_estimators):',
    '    stump = best one-split tree on weighted data',
    '    err = sum(w[misclassified])',
    '    alpha = 0.5 * log((1 - err) / err)     # vote strength',
    '    w *= exp(alpha) on mistakes, exp(-alpha) on hits; normalise',
    'predict = sign(sum(alpha_m * stump_m(x)))',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), X = toXY(pts), { y, note: classNote } = binaryLabels(pts), ys = y.map(v => (v ? 1 : -1)), n = X.length
    let w = new Array(n).fill(1 / n)
    const stumps: { t: ReturnType<typeof buildTree>; a: number }[] = []
    const F = (x: number[]) => stumps.reduce((s, st) => s + st.a * (predictTree(st.t, x) ? 1 : -1), 0)
    for (let m = 0; m < +p.rounds; m++) {
      const t = buildTree(X, y, { maxDepth: 1, criterion: 'gini', nClasses: 2, weights: w })
      const pred = X.map(x => (predictTree(t, x) ? 1 : -1))
      const err = Math.min(1 - 1e-6, Math.max(1e-6, w.reduce((s, wi, i) => (pred[i] !== ys[i] ? s + wi : s), 0)))
      const a = 0.5 * Math.log((1 - err) / err)
      stumps.push({ t, a })
      const ww = w.slice()
      w = w.map((wi, i) => wi * Math.exp(-a * ys[i] * pred[i]))
      const z = w.reduce((s, v) => s + v, 0)
      w = w.map(v => v / z)
      const acc = mean(X.map((x, i) => ((F(x) >= 0 ? 1 : 0) === y[i] ? 1 : 0))), mm = m, wn = w.slice()
      const thr = t.thr ?? 0, feat = t.feat ?? 0, rule = t.left ? `${feat === 0 ? 'x' : 'y'} ≤ ${fmt(thr, 2)}` : 'no split'
      rec.f(() => ({
        line: mm === 0 ? 3 : 6, note: `Round ${mm + 1}: ${t.left ? `stump on ${rule}` : 'no split helps any more'}, weighted error ${fmt(err)}, alpha ${fmt(a)}. Misclassified points grow for the next round.${mm === 0 ? classNote : ''}`,
        vars: { m: mm + 1, err: fmt(err), alpha: fmt(a), 'ensemble acc': `${fmt(acc * 100, 1)}%` }, row: [mm + 1, rule, fmt(err), fmt(a), `${fmt(acc * 100, 1)}%`],
        panels: [
          { kind: 'plane', title: 'This stump (point size = weight it saw)', x: e.x, y: e.y, lines: !t.left ? [] : [feat === 0 ? { x1: thr, y1: e.y[0], x2: thr, y2: e.y[1], tone: 'accent', w: 2.5 } : { x1: e.x[0], y1: thr, x2: e.x[1], y2: thr, tone: 'accent', w: 2.5 }], points: pts.map((q, i) => ({ x: q.x, y: q.y, c: y[i], r: 2.5 + Math.sqrt(ww[i] * n) * 3, ring: pred[i] !== ys[i] ? 'bad' : undefined })) },
          { kind: 'plane', title: 'Weighted vote so far', x: e.x, y: e.y, legend: classLegend(2), region: { ...regionGrid(e.x, e.y, (a1, b1) => (F([a1, b1]) >= 0 ? 1 : 0), 30, 22), o: 0.18 }, points: pts.map((q, i) => ({ x: q.x, y: q.y, c: y[i], r: 2.5 + Math.sqrt(wn[i] * n) * 3 })) },
        ],
      }))
    }
    const acc = mean(X.map((x, i) => ((F(x) >= 0 ? 1 : 0) === y[i] ? 1 : 0)))
    return { headline: `${p.rounds} stumps combined: training accuracy ${fmt(acc * 100, 1)}%`, metrics: { accuracy: `${fmt(acc * 100, 1)}%` }, columns: ['round', 'stump', 'weighted error', 'alpha', 'ensemble accuracy'] }
  },
  complexity: { time: 'O(M · d · n log n)', space: 'O(n + M)', note: 'Sequential: each round depends on the last.', model: n => n * Math.log2(n), sizes: [200, 400, 800, 1600], gen: (n, s) => moons(n, s) },
}

// ============ Grid and random search ============
export const gridsearch: Algo = {
  id: 'gridsearch',
  name: 'Grid and random search',
  topics: ['M054', 'M056'],
  data: 'labeled',
  params: [
    { key: 'mode', label: 'Search', type: 'select', default: 'grid', options: [{ value: 'grid', label: 'GridSearchCV' }, { value: 'random', label: 'RandomizedSearchCV (12 draws)' }] },
    { key: 'cv', label: 'CV folds', type: 'range', min: 2, max: 5, step: 1, default: 3 },
  ],
  presets: [{ id: 'moons', name: 'Moons', make: s => moons(70, s, 0.25) }],
  code: [
    "params = {'max_depth': [1..6], 'min_samples_leaf': [1, 2, 4, 8, 16]}",
    'for combo in grid (or random sample of it):',
    '    score = cross_val_score(DecisionTree(**combo), X, y, cv).mean()',
    'best = argmax(score)                    # then refit on all training data',
  ],
  run(pts: Pt[], p, rec) {
    const X = toXY(pts), y = labels(pts), nc = nClassesOf(pts), n = X.length, k = Math.min(+p.cv, n), g = rng(7)
    const depths = [1, 2, 3, 4, 5, 6], leaves = [1, 2, 4, 8, 16]
    const order = g.shuffle(range(n))
    const fold = new Array(n).fill(0); order.forEach((i, j) => (fold[i] = j % k))
    const cvs = (d: number, l: number) => mean(range(k).map(f => { const tr = range(n).filter(i => fold[i] !== f), va = range(n).filter(i => fold[i] === f); const t = buildTree(tr.map(i => X[i]), tr.map(i => y[i]), { maxDepth: d, minLeaf: l, criterion: 'gini', nClasses: nc }); return mean(va.map(i => (predictTree(t, X[i]) === y[i] ? 1 : 0))) }))
    const M: (number | null)[][] = leaves.map(() => depths.map(() => null))
    let combos = depths.flatMap((_d, di) => leaves.map((_l, li) => [di, li]))
    if (p.mode === 'random') combos = g.shuffle(combos).slice(0, 12)
    let best = { s: -1, d: 0, l: 0 }
    combos.forEach(([di, li]) => {
      const s = cvs(depths[di], leaves[li])
      M[li][di] = s
      if (s > best.s) best = { s, d: depths[di], l: leaves[li] }
      const snap = M.map(row => row.slice()), bb = { ...best }
      rec.f(() => ({ line: 3, note: `max_depth=${depths[di]}, min_samples_leaf=${leaves[li]} → CV accuracy ${fmt(s, 3)}. Best so far: depth ${bb.d}, leaf ${bb.l}.`, vars: { max_depth: depths[di], min_samples_leaf: leaves[li], score: fmt(s, 3), best: fmt(bb.s, 3) }, row: [depths[di], leaves[li], fmt(s, 3)], panels: [{ kind: 'heat', title: 'CV accuracy (rows: min_samples_leaf, cols: max_depth)', rows: leaves.map(String), cols: depths.map(String), values: snap, scale: 'seq', domain: [1 / Math.max(2, nc), 1], fmt: 2, highlight: [[li, di]] }] }))
    })
    rec.f(() => ({ line: 4, note: `Best: max_depth=${best.d}, min_samples_leaf=${best.l} (${fmt(best.s, 3)}). ${p.mode === 'random' ? `Random search tried ${combos.length} of 30 combinations.` : 'Grid search tried all 30 combinations.'}`, panels: [] }))
    return { headline: `Best max_depth=${best.d}, min_samples_leaf=${best.l}: CV ${fmt(best.s, 3)}`, metrics: { evaluated: combos.length, best: fmt(best.s, 3) }, columns: ['max_depth', 'min_samples_leaf', 'CV accuracy'] }
  },
  complexity: { time: 'O(#combos · folds · cost(fit))', space: 'O(#combos)', note: 'Grid cost multiplies with every hyperparameter you add.', model: n => n * Math.log2(n), sizes: [100, 200, 400], gen: (n, s) => moons(n, s) },
}

// ============ Bayesian optimisation (GP + UCB) ============
export const bayesopt: Algo = {
  id: 'bayesopt',
  name: 'Bayesian optimisation (GP + UCB)',
  topics: ['M055'],
  data: 'none',
  params: [
    { key: 'iters', label: 'Evaluations', type: 'range', min: 3, max: 15, step: 1, default: 9 },
    { key: 'kappa', label: 'Exploration κ', type: 'range', min: 0, max: 4, step: 0.25, default: 2 },
    { key: 'ls', label: 'Kernel length-scale', type: 'range', min: 0.3, max: 3, step: 0.1, default: 1 },
  ],
  presets: [{ id: 'f', name: 'Hidden score vs log10(C)', make: () => null }],
  code: [
    'tried = [2 random points]',
    'for t in range(evaluations):',
    '    gp.fit(tried_x, tried_score)          # surrogate: mean and uncertainty',
    '    ucb(x) = mu(x) + kappa * sigma(x)',
    '    x_next = argmax ucb(x)',
    '    tried.append((x_next, objective(x_next)))   # the expensive step',
  ],
  run(_d, p, rec) {
    const f = (x: number) => 0.78 + 0.12 * Math.exp(-((x - 0.6) ** 2) / 0.8) + 0.05 * Math.sin(3 * x) - 0.02 * x * x
    const dom: XY = [-3, 3], grid = range(121).map(i => dom[0] + (i / 120) * (dom[1] - dom[0]))
    const ls = +p.ls, kr = (a: number, b: number) => Math.exp(-((a - b) ** 2) / (2 * ls * ls))
    const tx = [-2.2, 2.4], ty = tx.map(f)
    const gp = () => {
      const m = mean(ty), K = tx.map(a => tx.map(b => kr(a, b) + (a === b ? 1e-4 : 0)))
      const alpha = solve(K, ty.map(v => v - m))
      return grid.map(x => {
        const ks = tx.map(a => kr(a, x))
        const mu = m + ks.reduce((s, v, i) => s + v * alpha[i], 0)
        const v = solve(K, ks)
        const sd = Math.sqrt(Math.max(1e-9, 1 - ks.reduce((s, kv, i) => s + kv * v[i], 0))) * Math.max(0.02, std(ty) || 0.05)
        return { x, mu, sd }
      })
    }
    for (let t = 0; t < +p.iters; t++) {
      const G = gp(), ucb = G.map(gg => gg.mu + +p.kappa * gg.sd), ni = argmax(ucb), nx = G[ni].x, ny = f(nx)
      const snapX = tx.slice(), snapY = ty.slice(), tt = t
      rec.f(() => ({
        line: 5, note: `Evaluation ${tt + 3}: the surrogate is most promising at log10(C) = ${fmt(nx, 2)} (UCB ${fmt(ucb[ni], 3)}). Real score there: ${fmt(ny, 3)}.`,
        vars: { t: tt + 1, x_next: fmt(nx, 2), score: fmt(ny, 3), best: fmt(Math.max(...snapY, ny), 3) }, row: [tt + 1, fmt(nx, 2), fmt(ny, 3)],
        panels: [
          { kind: 'plane', title: 'Surrogate (gold) with ±2σ band, hidden truth (dashed)', x: dom, y: [0.55, 1.05], xLabel: 'log10(C)', yLabel: 'CV score', legend: [{ tone: 'muted', label: 'true objective' }, { tone: 'accent', label: 'GP mean' }, { tone: 'cyan', label: 'UCB' }], paths: [{ pts: [...G.map(gg => [gg.x, gg.mu + 2 * gg.sd] as XY), ...G.slice().reverse().map(gg => [gg.x, gg.mu - 2 * gg.sd] as XY)], tone: 'accent', fill: true, o: 0.15, w: 0 }, { pts: grid.map(x => [x, f(x)] as XY), tone: 'muted', dash: true, w: 1.5 }, { pts: G.map(gg => [gg.x, gg.mu] as XY), tone: 'accent', w: 2 }, { pts: G.map((gg, i) => [gg.x, Math.min(1.05, ucb[i])] as XY), tone: 'cyan', w: 1.5 }], lines: [{ x1: nx, y1: 0.55, x2: nx, y2: 1.05, tone: 'cyan', dash: true }], points: snapX.map((x, i) => ({ x, y: snapY[i], c: -1, tone: 'ink' as const, r: 5 })) },
        ],
      }))
      tx.push(nx); ty.push(ny)
    }
    const bi = argmax(ty)
    return { headline: `Best log10(C) = ${fmt(tx[bi], 2)} with score ${fmt(ty[bi], 3)} after ${tx.length} evaluations`, metrics: { evaluations: tx.length, best: fmt(ty[bi], 3) }, columns: ['step', 'x tried', 'score'] }
  },
  complexity: { time: 'O(t³) per GP fit (t = evaluations)', space: 'O(t²)', note: 'Worth it when each evaluation (a full training run) is expensive.', model: n => n ** 3, sizes: [], gen: () => null },
}

