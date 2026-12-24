import { linearish, wave } from '../datasets'
import { extent, lstsq, mean, median, polyEval, polyRow, quantile, r2score, range, rng, sampleCurve } from '../math'
import { autoScaler, buildTree, predictTree, SCALE_NOTE, type TreeNode } from '../models'
import { fmt, plus, pts2scene } from '../scene'
import type { Algo, PlanePanel, Pt, RunResult, TreeNode as VNode, XY } from '../types'

const xs = (p: Pt[]) => p.map(q => q.x)
const ys = (p: Pt[]) => p.map(q => q.y)

// ============ OLS via gradient descent ============
export const ols: Algo = {
  id: 'ols',
  name: 'Linear regression (OLS)',
  topics: ['M025', 'M026', 'M008', 'M003', 'M009', 'M010'],
  data: 'points',
  params: [
    { key: 'lr', label: 'Learning rate', type: 'range', min: 0.001, max: 0.05, step: 0.001, default: 0.02 },
    { key: 'epochs', label: 'Epochs', type: 'range', min: 5, max: 400, step: 5, default: 120 },
  ],
  presets: [
    { id: 'line', name: 'Noisy straight line', make: s => linearish(30, s) },
    { id: 'curve', name: 'Curved data (assumption breaks)', make: s => wave(30, s) },
    { id: 'outliers', name: 'Line with outliers', make: s => linearish(30, s, 1.4, 1, 1, 3) },
  ],
  code: [
    'def fit(X, y, lr, epochs):',
    '    w, b = 0.0, 0.0                       # parameters (learned)',
    '    for epoch in range(epochs):           # lr, epochs = hyperparameters',
    '        y_hat = w * X + b',
    '        grad_w = -2 / n * sum((y - y_hat) * X)',
    '        grad_b = -2 / n * sum(y - y_hat)',
    '        w, b = w - lr * grad_w, b - lr * grad_b',
    '    # closed form: [b, w] = (XᵀX)⁻¹ Xᵀ y',
    '    resid = y - (w * X + b)               # check the assumptions',
  ],
  run(pts: Pt[], p, rec): RunResult {
    const n = pts.length, X = xs(pts), Y = ys(pts), e = extent(pts)
    // descend on z (x itself, or standardised x when its scale is large); w and b are always in original units
    const sc = autoScaler(X.map(x => [x])), Z = X.map(x => sc.apply([x])[0])
    let wz = 0, bz = 0, w = 0, b = 0
    const mse = () => mean(pts.map(q => (q.y - (w * q.x + b)) ** 2))
    const mse0 = mse()
    const loss: XY[] = []
    const scene = (): PlanePanel => ({
      kind: 'plane', x: e.x, y: e.y, xLabel: 'x (feature)', yLabel: 'y (label)',
      lines: [...pts.map(q => ({ x1: q.x, y1: q.y, x2: q.x, y2: w * q.x + b, tone: 'muted' as const, w: 1, dash: true })), { x1: e.x[0], y1: w * e.x[0] + b, x2: e.x[1], y2: w * e.x[1] + b, tone: 'accent', w: 2.5 }],
      points: pts2scene(pts, () => ({ c: -1, tone: 'c0' })),
    })
    const lossPanel = (): PlanePanel => ({ kind: 'plane', title: 'Mean squared error', x: [0, +p.epochs], y: [0, Math.max(1, ...loss.map(l => l[1])) * 1.05], xLabel: 'epoch', yLabel: 'MSE', paths: [{ pts: loss.slice(), tone: 'accent', w: 2 }] })
    rec.f(() => ({ line: 2, note: `Start with a flat line through zero. The dashed segments are the errors.${sc.on ? SCALE_NOTE : ''}`, vars: { w: 0, b: 0, MSE: fmt(mse()) }, panels: [scene()] }))
    const E = +p.epochs, every = Math.max(1, Math.floor(E / 40))
    for (let ep = 0; ep < E; ep++) {
      let gw = 0, gb = 0
      for (let i = 0; i < n; i++) { const err = Y[i] - (wz * Z[i] + bz); gw += err * Z[i]; gb += err }
      gw *= -2 / n; gb *= -2 / n
      wz -= +p.lr * gw; bz -= +p.lr * gb
      ;[b, w] = sc.unscale([bz, wz])
      const m = mse()
      loss.push([ep + 1, m])
      if (!Number.isFinite(m) || m > 1e6 * (mse0 + 1)) {
        rec.f(() => ({ line: 7, note: 'The loss exploded. The learning rate is too large, so each step overshoots. Lower it and run again.', vars: { w: fmt(w), b: fmt(b) }, panels: [scene()] }))
        return { headline: 'Diverged: learning rate too high', metrics: { MSE: '∞' }, columns: ['epoch', 'w', 'b', 'MSE'] }
      }
      if (ep < 3 || ep % every === 0 || ep === E - 1) {
        const ww = w, bb = b, gww = gw, gbb = gb, ee = ep
        rec.f(() => ({ line: ee < 3 ? 5 + (ee % 3) : 7, note: `Epoch ${ee + 1}: step against the gradient. MSE is now ${fmt(m)}.`, vars: { epoch: ee + 1, grad_w: fmt(gww), grad_b: fmt(gbb), w: fmt(ww), b: fmt(bb), MSE: fmt(m) }, row: [ee + 1, fmt(ww), fmt(bb), fmt(m)], panels: [scene(), lossPanel()] }))
      }
    }
    const [b0, w0] = lstsq(X.map(x => [1, x]), Y)
    rec.f(() => ({ line: 8, note: `The normal equation gives w = ${fmt(w0)}, b = ${fmt(b0)}. Gradient descent reached w = ${fmt(w)}, b = ${fmt(b)}.`, vars: { 'w (closed)': fmt(w0), 'b (closed)': fmt(b0), 'w (GD)': fmt(w), 'b (GD)': fmt(b) }, panels: [scene(), lossPanel()] }))
    const fitted = X.map(x => w0 * x + b0), res = Y.map((y, i) => y - fitted[i])
    const fe = extent(fitted.map((f, i) => ({ x: f, y: res[i] })))
    const r2 = r2score(Y, fitted)
    rec.f(() => ({ line: 9, note: 'Residuals vs fitted values should look like a structureless band around 0. A curve or a funnel means an assumption is broken.', vars: { R2: fmt(r2) }, panels: [{ kind: 'plane', title: 'Residuals vs fitted', x: fe.x, y: fe.y, xLabel: 'fitted ŷ', yLabel: 'residual', lines: [{ x1: fe.x[0], y1: 0, x2: fe.x[1], y2: 0, tone: 'muted', dash: true }], points: fitted.map((f, i) => ({ x: f, y: res[i], c: -1, tone: 'c1' as const })) }] }))
    return { headline: `ŷ = ${fmt(w0)}·x ${plus(b0)}  (R² = ${fmt(r2)})`, metrics: { w: fmt(w0), b: fmt(b0), 'R²': fmt(r2), 'final MSE': fmt(mse()) }, columns: ['epoch', 'w', 'b', 'MSE'] }
  },
  complexity: { time: 'O(epochs · n · d) for GD; O(n·d² + d³) closed form', space: 'O(n · d)', note: 'One epoch touches every sample once.', model: n => n, sizes: [1000, 2000, 4000, 8000, 16000], gen: (n, s) => linearish(n, s) },
}

// ============ Polynomial degree sweep: bias vs variance ============
export const biasvar: Algo = {
  id: 'biasvar',
  name: 'Polynomial fit: bias vs variance',
  topics: ['M012', 'M027', 'M011'],
  data: 'points',
  params: [
    { key: 'maxDeg', label: 'Highest degree', type: 'range', min: 2, max: 12, step: 1, default: 10 },
    { key: 'test', label: 'Test share', type: 'range', min: 0.2, max: 0.5, step: 0.05, default: 0.3 },
    { key: 'seed', label: 'Split seed', type: 'range', min: 1, max: 99, step: 1, default: 4 },
  ],
  presets: [{ id: 'wave', name: 'Noisy wave', make: s => wave(26, s) }, { id: 'line', name: 'Straight line', make: s => linearish(24, s) }],
  code: [
    'X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size)',
    'for degree in range(0, max_degree + 1):',
    '    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())',
    '    model.fit(X_tr, y_tr)',
    '    train_err = mse(y_tr, model.predict(X_tr))',
    '    test_err  = mse(y_te, model.predict(X_te))   # the honest score',
  ],
  run(pts: Pt[], p, rec) {
    const g = rng(+p.seed), e = extent(pts)
    const idx = g.shuffle(range(pts.length)), nTe = Math.max(2, Math.round(pts.length * +p.test))
    const te = new Set(idx.slice(0, nTe))
    const tr = pts.filter((_, i) => !te.has(i)), tt = pts.filter((_, i) => te.has(i))
    const lo = e.x[0], hi = e.x[1], sc = (x: number) => ((x - lo) / (hi - lo)) * 2 - 1
    const errs: { d: number; tr: number; te: number }[] = []
    const base = (curve?: XY[]): PlanePanel => ({ kind: 'plane', x: e.x, y: e.y, legend: [{ tone: 'c0', label: 'train' }, { tone: 'c1', label: 'test' }], paths: curve ? [{ pts: curve, tone: 'accent', w: 2.5 }] : [], points: [...tr.map(q => ({ x: q.x, y: q.y, c: 0 })), ...tt.map(q => ({ x: q.x, y: q.y, c: 1 }))] })
    rec.f(() => ({ line: 1, note: `${tr.length} training points (cyan) and ${tt.length} held-out test points (pink).`, panels: [base()] }))
    const maxD = Math.min(+p.maxDeg, tr.length - 2)
    const fits = range(maxD + 1).map(d => lstsq(tr.map(q => polyRow(sc(q.x), d)), ys(tr), 1e-6))
    const lowest = Math.min(...fits.map(w => mean(tr.map(q => (q.y - polyEval(w, sc(q.x))) ** 2)))) // what a flexible curve reaches on the training rows
    for (let d = 0; d <= maxD; d++) {
      const w = fits[d]
      const f = (x: number) => polyEval(w, sc(x))
      const trE = mean(tr.map(q => (q.y - f(q.x)) ** 2)), teE = mean(tt.map(q => (q.y - f(q.x)) ** 2))
      errs.push({ d, tr: trE, te: teE })
      const snap = errs.slice(), yMax = Math.min(Math.max(...snap.map(s => Math.max(s.tr, s.te))) * 1.1, 60)
      const curve = sampleCurve(e.x, f, 120).map(([x, y]) => [x, Math.max(e.y[0] - 5, Math.min(e.y[1] + 5, y))] as XY)
      const top = snap.reduce((m, s) => (s.te < m.te ? s : m))
      const verdict = trE > 2 * lowest ? 'Too simple: it misses the pattern even on the training rows (bias).' : teE > top.te * 1.2 ? `Test error is above the ${fmt(top.te)} of degree ${top.d}: the curve now chases noise (variance).` : 'Flexible enough to follow the pattern.'
      rec.f(() => ({ line: 6, note: `Degree ${d}: train MSE ${fmt(trE)}, test MSE ${fmt(teE)}. ${verdict}`, vars: { degree: d, train_err: fmt(trE), test_err: fmt(teE) }, row: [d, fmt(trE), fmt(teE)], panels: [base(curve), { kind: 'plane', title: 'Error vs model complexity', x: [0, maxD], y: [0, yMax], xLabel: 'degree', yLabel: 'MSE', legend: [{ tone: 'c0', label: 'train' }, { tone: 'c1', label: 'test' }], paths: [{ pts: snap.map(s => [s.d, Math.min(s.tr, yMax)] as XY), tone: 'c0', w: 2 }, { pts: snap.map(s => [s.d, Math.min(s.te, yMax)] as XY), tone: 'c1', w: 2 }], points: [...snap.map(s => ({ x: s.d, y: Math.min(s.tr, yMax), c: 0, r: 3 })), ...snap.map(s => ({ x: s.d, y: Math.min(s.te, yMax), c: 1, r: 3 }))] }] }))
    }
    const best = errs.reduce((a, b) => (b.te < a.te ? b : a))
    return { headline: `Best test error at degree ${best.d} (MSE ${fmt(best.te)})`, metrics: { 'best degree': best.d, 'test MSE': fmt(best.te) }, columns: ['degree', 'train MSE', 'test MSE'] }
  },
  complexity: { time: 'O(n · d² + d³) per degree', space: 'O(n · d)', note: 'Each degree solves a (d+1)×(d+1) system.', model: n => n, sizes: [1000, 2000, 4000, 8000], gen: (n, s) => wave(n, s) },
}

// ============ Regularisation path ============
export function regData(seed: number) {
  const g = rng(seed)
  const n = 50, d = 6, beta = [3, -2, 0, 0, 1.5, 0]
  const X = range(n).map(() => { const z = g.normal(); return range(d).map(j => (j === 3 ? z * 0.9 + g.normal() * 0.3 : j === 0 ? z : g.normal())) })
  const y = X.map(row => row.reduce((s, v, j) => s + v * beta[j], 0) + g.normal())
  return { X, y, beta }
}
export const regpath: Algo = {
  id: 'regpath',
  name: 'Ridge, Lasso and Elastic Net paths',
  topics: ['M028', 'M029', 'M030'],
  data: 'none',
  params: [
    { key: 'penalty', label: 'Penalty', type: 'select', default: 'lasso', options: [{ value: 'ridge', label: 'Ridge (L2)' }, { value: 'lasso', label: 'Lasso (L1)' }, { value: 'enet', label: 'Elastic Net' }] },
    { key: 'l1', label: 'l1_ratio (Elastic Net)', type: 'range', min: 0.1, max: 0.9, step: 0.1, default: 0.5 },
    { key: 'seed', label: 'Data seed', type: 'range', min: 1, max: 99, step: 1, default: 2 },
  ],
  presets: [{ id: 'six', name: 'Six features, three useful', make: () => null }],
  code: [
    'X = StandardScaler().fit_transform(X)',
    'for alpha in alphas (large → small):',
    '    for sweep in range(100):              # coordinate descent',
    '        for j in features:',
    '            rho = X[:, j] @ (y - X @ w + X[:, j] * w[j]) / n',
    '            w[j] = soft_threshold(rho, alpha*l1) / (1 + alpha*(1-l1))',
    '    record w                               # one point on the path',
  ],
  run(_d, p, rec) {
    const { X, y, beta } = regData(+p.seed)
    const n = X.length, d = X[0].length
    const mu = range(d).map(j => mean(X.map(r0 => r0[j]))), sd = range(d).map(j => Math.sqrt(mean(X.map(r0 => (r0[j] - mu[j]) ** 2))))
    const Z = X.map(r0 => r0.map((v, j) => (v - mu[j]) / sd[j])), ym = mean(y), yc = y.map(v => v - ym)
    const l1 = p.penalty === 'ridge' ? 0 : p.penalty === 'lasso' ? 1 : +p.l1
    const alphas = range(22).map(i => 10 ** (1.3 - i * 0.16))
    const w = new Array(d).fill(0)
    const paths: XY[][] = range(d).map(() => [])
    const soft = (v: number, t: number) => Math.sign(v) * Math.max(0, Math.abs(v) - t)
    const names = range(d).map(j => `x${j + 1}`)
    rec.f(() => ({ line: 1, note: `True coefficients are [${beta.join(', ')}]: three features are useless. x4 is a noisy copy of x1.`, panels: [{ kind: 'bars', title: 'True coefficients', items: beta.map((v, j) => ({ label: names[j], value: v, tone: 'muted' })) }] }))
    for (const a of alphas) {
      for (let sweep = 0; sweep < 100; sweep++) {
        let maxD = 0
        for (let j = 0; j < d; j++) {
          let rho = 0
          for (let i = 0; i < n; i++) { let pred = 0; for (let k = 0; k < d; k++) pred += Z[i][k] * w[k]; rho += Z[i][j] * (yc[i] - pred + Z[i][j] * w[j]) }
          rho /= n
          const nw = soft(rho, a * l1) / (1 + a * (1 - l1))
          maxD = Math.max(maxD, Math.abs(nw - w[j]))
          w[j] = nw
        }
        if (maxD < 1e-6) break
      }
      w.forEach((v, j) => paths[j].push([Math.log10(a), v]))
      const snap = w.slice(), nz = snap.filter(v => Math.abs(v) > 1e-6).length, ps = paths.map(pp => pp.slice())
      rec.f(() => ({
        line: 7, note: `alpha = ${fmt(a, 4)}: ${nz} non-zero coefficient(s). ${l1 === 0 ? 'L2 shrinks all coefficients smoothly but rarely to zero.' : p.penalty === 'enet' ? (nz === 0 ? 'The penalty still holds every coefficient at zero.' : `${nz < d ? 'The L1 part sets weak features to zero.' : 'The L1 part is now too weak to remove a feature.'} ${Math.min(snap[0], snap[3]) > snap[0] / 2 ? 'The L2 part shares the weight between the twins' : 'The L2 part is too weak to keep sharing between the twins'} x1 (${fmt(snap[0], 2)}) and x4 (${fmt(snap[3], 2)}).`) : nz < d ? 'L1 sets weak features exactly to zero.' : 'The penalty is now too weak to remove any feature.'}`,
        vars: { alpha: fmt(a, 4), nonzero: nz, ...Object.fromEntries(snap.map((v, j) => [`w${j + 1}`, fmt(v)])) },
        row: [fmt(a, 4), nz, snap.map(v => fmt(v, 2)).join(', ')],
        panels: [
          { kind: 'bars', title: 'Coefficients now', domain: [-3.5, 3.5], items: snap.map((v, j) => ({ label: names[j], value: v, tone: j === 0 ? 'c0' : j === 1 ? 'c1' : j === 4 ? 'c2' : 'muted' })) },
          { kind: 'plane', title: 'Coefficient path', x: [Math.log10(alphas[alphas.length - 1]), Math.log10(alphas[0])], y: [-3.5, 3.5], xLabel: 'log10(alpha)', yLabel: 'coefficient', paths: ps.map((pp, j) => ({ pts: pp, tone: j === 0 ? 'c0' as const : j === 1 ? 'c1' as const : j === 4 ? 'c2' as const : 'muted' as const, w: 2, name: names[j] })) },
        ],
      }))
    }
    return { headline: `Final coefficients: ${w.map(v => fmt(v, 2)).join(', ')}`, metrics: { nonzero: w.filter(v => Math.abs(v) > 1e-6).length }, columns: ['alpha', 'non-zero', 'coefficients'] }
  },
  complexity: { time: 'O(sweeps · n · d²) per alpha (naive residuals)', space: 'O(n · d)', note: 'Benchmarked on n samples with 6 features.', model: n => n, sizes: [], gen: () => null },
}

// ============ Huber robust regression ============
export const huber: Algo = {
  id: 'huber',
  name: 'Huber robust regression (IRLS)',
  topics: ['M031'],
  data: 'points',
  params: [
    { key: 'eps', label: 'epsilon', type: 'range', min: 1, max: 3, step: 0.05, default: 1.35 },
    { key: 'iters', label: 'Iterations', type: 'range', min: 1, max: 60, step: 1, default: 20 },
  ],
  presets: [{ id: 'out', name: 'Line with outliers', make: s => linearish(30, s, 1.2, 1, 0.8, 4) }, { id: 'clean', name: 'Clean line', make: s => linearish(30, s) }],
  code: [
    'w = ols_fit(X, y)                          # start from least squares',
    'for it in range(iters):',
    '    r = y - X @ w;  s = median(|r|) / 0.6745     # robust scale',
    '    weight = 1 if |r| <= eps*s else eps*s/|r|',
    '    w = weighted_least_squares(X, y, weight)',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), X = pts.map(q => [1, q.x]), Y = ys(pts)
    const ols0 = lstsq(X, Y)
    let w = ols0.slice(), wt = pts.map(() => 1)
    const scene = (): PlanePanel => ({ kind: 'plane', x: e.x, y: e.y, legend: [{ tone: 'muted', label: 'OLS' }, { tone: 'accent', label: 'Huber' }], lines: [{ x1: e.x[0], y1: ols0[0] + ols0[1] * e.x[0], x2: e.x[1], y2: ols0[0] + ols0[1] * e.x[1], tone: 'muted', dash: true, w: 2 }, { x1: e.x[0], y1: w[0] + w[1] * e.x[0], x2: e.x[1], y2: w[0] + w[1] * e.x[1], tone: 'accent', w: 2.5 }], points: pts.map((q, i) => ({ x: q.x, y: q.y, c: -1, tone: wt[i] < 0.99 ? 'bad' : 'c0', r: 2.5 + wt[i] * 3.5 })) })
    rec.f(() => ({ line: 1, note: 'Ordinary least squares gets dragged toward the outliers because squared errors punish them heavily.', vars: { w: fmt(ols0[1]), b: fmt(ols0[0]) }, panels: [scene()] }))
    for (let it = 0; it < +p.iters; it++) {
      const res = pts.map((q, i) => Y[i] - (w[0] + w[1] * q.x))
      const s = median(res.map(Math.abs)) / 0.6745 || 1
      wt = res.map(v => (Math.abs(v) <= +p.eps * s ? 1 : (+p.eps * s) / Math.abs(v)))
      const sw = wt.map(Math.sqrt)
      w = lstsq(X.map((row, i) => row.map(v => v * sw[i])), Y.map((v, i) => v * sw[i]))
      const ww = w.slice(), down = wt.filter(v => v < 0.99).length, ss = s
      rec.f(() => ({ line: 5, note: `Iteration ${it + 1}: ${down} point(s) down-weighted (red, smaller). The fit moves back toward the bulk of the data.`, vars: { it: it + 1, scale: fmt(ss), w: fmt(ww[1]), b: fmt(ww[0]) }, row: [it + 1, fmt(ww[1]), fmt(ww[0]), down], panels: [scene()] }))
    }
    return { headline: `Huber: ŷ = ${fmt(w[1])}·x ${plus(w[0])} vs OLS ${fmt(ols0[1])}·x ${plus(ols0[0])}`, metrics: { 'Huber slope': fmt(w[1]), 'OLS slope': fmt(ols0[1]) }, columns: ['iteration', 'w', 'b', 'down-weighted'] }
  },
  complexity: { time: 'O(iters · n · d²)', space: 'O(n · d)', note: 'Each iteration is a weighted least-squares solve.', model: n => n, sizes: [1000, 2000, 4000, 8000], gen: (n, s) => linearish(n, s, 1.2, 1, 0.8, 4) },
}

// ============ Decision-tree regression ============
function toVisualTree(node: TreeNode, fmtLeaf: (n: TreeNode) => string, names = ['x', 'y'], active?: string): VNode[] {
  const out: VNode[] = []
  const walk = (nd: TreeNode, parent?: string, edge?: string) => {
    const leaf = !nd.left
    out.push({ id: nd.id, parent, edge, label: leaf ? fmtLeaf(nd) : `${names[nd.feat as number]} ≤ ${fmt(nd.thr as number, 2)}`, sub: `n=${nd.n}`, tone: leaf ? 'c2' : 'ink', active: nd.id === active })
    if (nd.left) walk(nd.left, nd.id, 'yes')
    if (nd.right) walk(nd.right, nd.id, 'no')
  }
  walk(node)
  return out
}
export { toVisualTree }

export const treereg: Algo = {
  id: 'treereg',
  name: 'Decision-tree regression',
  topics: ['M032'],
  data: 'points',
  params: [
    { key: 'depth', label: 'max_depth', type: 'range', min: 1, max: 6, step: 1, default: 3 },
    { key: 'minLeaf', label: 'min_samples_leaf', type: 'range', min: 1, max: 10, step: 1, default: 2 },
  ],
  presets: [{ id: 'wave', name: 'Noisy wave', make: s => wave(40, s) }, { id: 'line', name: 'Straight line', make: s => linearish(30, s) }],
  code: [
    'def grow(node, depth):',
    '    if depth == max_depth or len(node) < 2*min_leaf: make leaf (mean y)',
    '    for t in midpoints of sorted x:',
    '        cost = SSE(left of t) + SSE(right of t)',
    '    t* = argmin cost                       # best split',
    '    grow(left, depth + 1); grow(right, depth + 1)',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), X = pts.map(q => [q.x]), Y = ys(pts)
    const full = buildTree(X, Y, { maxDepth: +p.depth, minLeaf: +p.minLeaf, criterion: 'mse' })
    // Replay the tree breadth-first so each split is its own frame.
    const order: TreeNode[] = []
    const q: TreeNode[] = [full]
    while (q.length) { const nd = q.shift() as TreeNode; order.push(nd); if (nd.left) q.push(nd.left, nd.right as TreeNode) }
    const grown = new Set<string>()
    const prune = (nd: TreeNode): TreeNode => (grown.has(nd.id) && nd.left ? { ...nd, left: prune(nd.left), right: prune(nd.right as TreeNode) } : { ...nd, left: undefined, right: undefined, feat: undefined, thr: undefined })
    const ranges = (nd: TreeNode, lo: number, hi: number, acc: Record<string, XY>) => { acc[nd.id] = [lo, hi]; if (nd.left) { ranges(nd.left, lo, nd.thr as number, acc); ranges(nd.right as TreeNode, nd.thr as number, hi, acc) } return acc }
    const rg = ranges(full, e.x[0], e.x[1], {})
    const draw = (t: TreeNode, active: string) => {
      const f = (x: number) => predictTree(t, [x])
      return [
        { kind: 'plane' as const, x: e.x, y: e.y, rects: [{ x1: rg[active][0], x2: rg[active][1], y1: e.y[0], y2: e.y[1], tone: 'accent' as const, o: 0.08, fill: true }], paths: [{ pts: sampleCurve(e.x, f, 200), tone: 'accent' as const, w: 2.5 }], points: pts2scene(pts, () => ({ c: -1, tone: 'c0' })) },
        { kind: 'tree' as const, nodes: toVisualTree(t, nd => fmt(nd.value, 2), ['x'], active) },
      ]
    }
    for (const nd of order) {
      if (!nd.left) continue
      grown.add(nd.id)
      const t = prune(full), sse = (a: TreeNode) => a.impurity * a.n
      const gain = sse(nd) - sse(nd.left) - sse(nd.right as TreeNode)
      rec.f(() => ({ line: 5, note: `Split node ${nd.id} at x ≤ ${fmt(nd.thr as number, 2)}: squared error drops by ${fmt(gain, 2)}.`, vars: { node: nd.id, depth: nd.depth, n: nd.n, t: fmt(nd.thr as number, 2), 'SSE drop': fmt(gain, 2) }, row: [nd.id, nd.n, fmt(nd.thr as number, 2), fmt(gain, 2)], panels: draw(t, nd.id) }))
    }
    const mseF = mean(pts.map(q2 => (q2.y - predictTree(full, [q2.x])) ** 2))
    rec.f(() => ({ line: 2, note: `Leaves predict the mean of their points, giving a step function. Training MSE ${fmt(mseF)}.`, panels: draw(full, 'r') }))
    return { headline: `${order.filter(o => !o.left).length} leaves, training MSE ${fmt(mseF)}`, metrics: { leaves: order.filter(o => !o.left).length, MSE: fmt(mseF) }, columns: ['node', 'n', 'threshold', 'SSE drop'] }
  },
  complexity: { time: 'O(d · n log n · depth)', space: 'O(nodes)', note: 'Each level sorts and scans the samples in every node.', model: n => n * Math.log2(n), sizes: [200, 400, 800, 1600], gen: (n, s) => wave(n, s) },
}

// ============ Gradient boosting ============
export function leafOf(node: TreeNode, x: number[]): TreeNode {
  let cur = node
  while (cur.left && cur.right && cur.feat !== undefined) cur = x[cur.feat] <= (cur.thr as number) ? cur.left : cur.right
  return cur
}
export const gbrt: Algo = {
  id: 'gbrt',
  name: 'Gradient boosting (GBDT)',
  topics: ['M034', 'M035', 'M051'],
  data: 'points',
  params: [
    { key: 'stages', label: 'n_estimators', type: 'range', min: 1, max: 80, step: 1, default: 30 },
    { key: 'lr', label: 'learning_rate', type: 'range', min: 0.05, max: 1, step: 0.05, default: 0.3 },
    { key: 'depth', label: 'Tree depth', type: 'range', min: 1, max: 3, step: 1, default: 2 },
    { key: 'loss', label: 'Loss', type: 'select', default: 'squared', options: [{ value: 'squared', label: 'Squared error' }, { value: 'quantile', label: 'Quantile (M035)' }] },
    { key: 'alpha', label: 'Quantile alpha', type: 'range', min: 0.1, max: 0.9, step: 0.05, default: 0.9 },
    { key: 'lambda', label: 'Leaf L2 λ (XGBoost-style)', type: 'range', min: 0, max: 10, step: 0.5, default: 0 },
  ],
  presets: [{ id: 'wave', name: 'Noisy wave', make: s => wave(40, s) }, { id: 'line', name: 'Line with noise', make: s => linearish(40, s, 1, 0, 2) }],
  code: [
    'F = initial guess (mean or quantile of y)',
    'for m in range(n_estimators):',
    '    g = negative gradient of loss at F   # residuals for squared loss',
    '    tree = fit_small_tree(X, g)',
    '    leaf value = sum(g in leaf) / (count + λ)',
    '    F = F + learning_rate * tree(X)      # small correction',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), X = pts.map(q => [q.x]), Y = ys(pts), n = pts.length
    const quant = p.loss === 'quantile', a = +p.alpha, lam = +p.lambda
    const init = quant ? quantile(Y, a) : mean(Y)
    const F = new Array(n).fill(init)
    const trees: { t: TreeNode; vals: Map<string, number> }[] = []
    const predict = (x: number) => trees.reduce((s, tr) => s + +p.lr * (tr.vals.get(leafOf(tr.t, [x]).id) ?? 0), init)
    const lossOf = () => (quant ? mean(Y.map((y, i) => Math.max(a * (y - F[i]), (a - 1) * (y - F[i])))) : mean(Y.map((y, i) => (y - F[i]) ** 2)))
    const below = () => mean(Y.map((y, i) => (y <= F[i] + 1e-9 ? 1 : 0)))
    const curveHist: XY[] = []
    rec.f(() => ({ line: 1, note: `Start from a constant: ${quant ? `the ${a}-quantile` : 'the mean'} of y = ${fmt(init)}.`, vars: { F0: fmt(init) }, panels: [{ kind: 'plane', x: e.x, y: e.y, lines: [{ x1: e.x[0], y1: init, x2: e.x[1], y2: init, tone: 'accent', w: 2.5 }], points: pts2scene(pts, () => ({ c: -1, tone: 'c0' })) }] }))
    for (let m = 0; m < +p.stages; m++) {
      const grad = Y.map((y, i) => (quant ? (y > F[i] ? a : a - 1) : y - F[i]))
      const t = buildTree(X, grad, { maxDepth: +p.depth, minLeaf: 2, criterion: 'mse' })
      const groups = new Map<string, number[]>()
      X.forEach((x, i) => { const id = leafOf(t, x).id; groups.set(id, [...(groups.get(id) ?? []), i]) })
      const vals = new Map<string, number>()
      groups.forEach((ids, id) => {
        if (quant) vals.set(id, quantile(ids.map(i => Y[i] - F[i]), a))
        else vals.set(id, ids.reduce((s, i) => s + grad[i], 0) / (ids.length + lam))
      })
      trees.push({ t, vals })
      for (let i = 0; i < n; i++) F[i] += +p.lr * (vals.get(leafOf(t, X[i]).id) ?? 0)
      const L = lossOf()
      curveHist.push([m + 1, L])
      const step = (x: number) => vals.get(leafOf(t, [x]).id) ?? 0
      const gE = extent(grad.map((v, i) => ({ x: pts[i].x, y: v })))
      const ch = curveHist.slice(), mm = m
      if (m < 12 || m % Math.max(1, Math.floor(+p.stages / 20)) === 0 || m === +p.stages - 1) rec.f(() => ({
        line: mm < 3 ? 3 + mm : 6, note: `Stage ${mm + 1}: a depth-${p.depth} tree fits the ${quant ? 'pseudo-residuals' : 'residuals'}; the ensemble adds ${p.lr}× its output. Loss ${fmt(L)}.${quant ? ` ${fmt(100 * below(), 1)}% of the points are now on or below the curve (target ${fmt(100 * a, 0)}%).` : ''}`,
        vars: { m: mm + 1, loss: fmt(L), trees: mm + 1 }, row: [mm + 1, fmt(L)],
        panels: [
          { kind: 'plane', title: 'Ensemble prediction F(x)', x: e.x, y: e.y, paths: [{ pts: sampleCurve(e.x, predict, 160), tone: 'accent', w: 2.5 }], points: pts2scene(pts, () => ({ c: -1, tone: 'c0' })) },
          { kind: 'plane', title: `What tree ${mm + 1} learned`, x: e.x, y: gE.y, xLabel: 'x', yLabel: quant ? 'pseudo-residual' : 'residual', paths: [{ pts: sampleCurve(e.x, step, 160), tone: 'cyan', w: 2 }], lines: [{ x1: e.x[0], y1: 0, x2: e.x[1], y2: 0, tone: 'muted', dash: true }], points: grad.map((v, i) => ({ x: pts[i].x, y: v, c: -1, tone: 'c1' as const, r: 3 })) },
          { kind: 'plane', title: 'Training loss', x: [0, +p.stages], y: [0, Math.max(...ch.map(c => c[1])) * 1.05], xLabel: 'stage', yLabel: 'loss', paths: [{ pts: ch, tone: 'accent', w: 2 }] },
        ],
      }))
    }
    return { headline: `${p.stages} trees, training loss ${fmt(lossOf())}${quant ? `, ${fmt(100 * below(), 1)}% of the points on or below the curve` : ''}`, metrics: { loss: fmt(lossOf()) }, columns: ['stage', 'loss'] }
  },
  complexity: { time: 'O(M · d · n log n)', space: 'O(M · leaves)', note: 'Trees are built one after another, so stages cannot run in parallel.', model: n => n * Math.log2(n), sizes: [200, 400, 800, 1600], gen: (n, s) => wave(n, s) },
}

// ============ Bagging / random-forest regression ============
export const forestreg: Algo = {
  id: 'forestreg',
  name: 'Bagging and random-forest regression',
  topics: ['M033', 'M049'],
  data: 'points',
  params: [
    { key: 'trees', label: 'n_estimators', type: 'range', min: 1, max: 40, step: 1, default: 15 },
    { key: 'depth', label: 'max_depth', type: 'range', min: 1, max: 8, step: 1, default: 5 },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 11 },
  ],
  presets: [{ id: 'wave', name: 'Noisy wave', make: s => wave(40, s, 0.5) }],
  code: [
    'trees = []',
    'for b in range(n_estimators):',
    '    idx = sample(range(n), n, replace=True)   # bootstrap',
    '    trees.append(DecisionTree(max_depth).fit(X[idx], y[idx]))',
    'predict(x) = mean(tree.predict(x) for tree in trees)',
  ],
  run(pts: Pt[], p, rec) {
    const g = rng(+p.seed), e = extent(pts), n = pts.length
    const trees: TreeNode[] = []
    const avg = (x: number) => mean(trees.map(t => predictTree(t, [x])))
    for (let b = 0; b < +p.trees; b++) {
      const idx = range(n).map(() => g.int(n))
      const cnt = new Array(n).fill(0); idx.forEach(i => cnt[i]++)
      const t = buildTree(idx.map(i => [pts[i].x]), idx.map(i => pts[i].y), { maxDepth: +p.depth, minLeaf: 1, criterion: 'mse' })
      trees.push(t)
      const oob = cnt.filter(c => c === 0).length
      const mse = mean(pts.map(q => (q.y - avg(q.x)) ** 2))
      const ts = trees.slice(), bb = b
      if (b < 10 || b === +p.trees - 1 || b % 5 === 0) rec.f(() => ({
        line: bb === 0 ? 3 : 4, note: `Tree ${bb + 1} sees a bootstrap sample (bigger dots were drawn more than once; ${oob} points were left out). The gold line averages all trees so far.`,
        vars: { b: bb + 1, 'out-of-bag': oob, 'ensemble MSE': fmt(mse) }, row: [bb + 1, oob, fmt(mse)],
        panels: [{ kind: 'plane', x: e.x, y: e.y, paths: [...ts.slice(-6).map(t => ({ pts: sampleCurve(e.x, x => predictTree(t, [x]), 100), tone: 'muted' as const, w: 1, o: 0.6 })), { pts: sampleCurve(e.x, x => mean(ts.map(t => predictTree(t, [x]))), 160), tone: 'accent', w: 2.5 }], points: pts.map((q, i) => ({ x: q.x, y: q.y, c: -1, tone: cnt[i] ? 'c0' : 'muted', r: 2.5 + cnt[i] * 1.6, o: cnt[i] ? 1 : 0.4 })) }],
      }))
    }
    const mse = mean(pts.map(q => (q.y - avg(q.x)) ** 2))
    return { headline: `${p.trees} trees averaged, training MSE ${fmt(mse)}`, metrics: { MSE: fmt(mse) }, columns: ['tree', 'out-of-bag', 'ensemble MSE'] }
  },
  complexity: { time: 'O(B · n log n · depth)', space: 'O(B · nodes)', note: 'Trees are independent, so they parallelise well (n_jobs=-1).', model: n => n * Math.log2(n), sizes: [200, 400, 800, 1600], gen: (n, s) => wave(n, s) },
}

