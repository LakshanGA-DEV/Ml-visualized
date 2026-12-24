// Visualisers that need their own model: neural network, bias-variance, residual checks, SVD, LIME, conformal, drift...
import { blobs, linearish, moons, rings, wave, xor } from '../datasets'
import { argmax, dist2, extent, lstsq, mean, polyRow, r2score, range, regionGrid, rng, sampleCurve, sigmoid, std } from '../math'
import { binaryLabels, buildTree, kmeansFit, labels, logisticFit, logisticProba, nClassesOf, predictTree, toXY } from '../models'
import { boundary, classLegend, fmt, pts2scene } from '../scene'
import type { Algo, BarsPanel, HeatPanel, NetPanel, PlanePanel, PPath, Pt, Tone, XY } from '../types'

// ============ Neural network (one hidden layer) ============
export interface Net { W1: number[][]; b1: number[]; w2: number[]; b2: number }
const act = { tanh: { f: Math.tanh, d: (a: number) => 1 - a * a }, relu: { f: (z: number) => Math.max(0, z), d: (a: number) => (a > 0 ? 1 : 0) } }
export function netForward(N: Net, x: number[], kind: 'tanh' | 'relu') {
  const h = N.W1.map((w, j) => act[kind].f(w[0] * x[0] + w[1] * x[1] + N.b1[j]))
  return { h, p: sigmoid(h.reduce((s, v, j) => s + v * N.w2[j], N.b2)) }
}
export const netLoss = (N: Net, X: number[][], y: number[], kind: 'tanh' | 'relu') => -mean(X.map((x, i) => { const p = Math.min(1 - 1e-12, Math.max(1e-12, netForward(N, x, kind).p)); return y[i] ? Math.log(p) : Math.log(1 - p) }))
/** Backpropagation for mean log-loss. */
export function netGrad(N: Net, X: number[][], y: number[], kind: 'tanh' | 'relu'): Net {
  const G: Net = { W1: N.W1.map(() => [0, 0]), b1: N.b1.map(() => 0), w2: N.w2.map(() => 0), b2: 0 }, n = X.length
  X.forEach((x, i) => {
    const { h, p } = netForward(N, x, kind), d2 = (p - y[i]) / n
    G.b2 += d2
    h.forEach((a, j) => { const d1 = d2 * N.w2[j] * act[kind].d(a); G.w2[j] += d2 * a; G.b1[j] += d1; G.W1[j][0] += d1 * x[0]; G.W1[j][1] += d1 * x[1] })
  })
  return G
}
export const mlp: Algo = {
  id: 'mlp',
  name: 'Neural network (one hidden layer)',
  topics: ['M001'],
  data: 'labeled',
  params: [
    { key: 'hidden', label: 'Hidden neurons', type: 'range', min: 1, max: 12, step: 1, default: 6 },
    { key: 'act', label: 'Activation', type: 'select', default: 'tanh', options: [{ value: 'tanh', label: 'tanh' }, { value: 'relu', label: 'ReLU' }] },
    { key: 'lr', label: 'Learning rate', type: 'range', min: 0.05, max: 3, step: 0.05, default: 1 },
    { key: 'epochs', label: 'Epochs', type: 'range', min: 10, max: 1500, step: 10, default: 600 },
    { key: 'seed', label: 'Seed for starting weights', type: 'range', min: 1, max: 99, step: 1, default: 3 },
  ],
  presets: [{ id: 'moons', name: 'Moons', make: s => moons(70, s, 0.12) }, { id: 'rings', name: 'Rings', make: s => rings(70, s) }, { id: 'xor', name: 'XOR', make: s => xor(70, s) }],
  code: [
    'W1, b1, w2, b2 = small random numbers',
    'for epoch in range(epochs):',
    '    H = act(X @ W1.T + b1)                  # hidden layer: new features',
    '    p = sigmoid(H @ w2 + b2)                # output layer',
    '    loss = -mean(y*log(p) + (1-y)*log(1-p))',
    '    d2 = p - y                              # error at the output',
    '    d1 = outer(d2, w2) * act_grad(H)        # error sent back (chain rule)',
    '    every weight -= lr * its gradient',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), { y, note } = binaryLabels(pts), raw = toXY(pts), kind = p.act as 'tanh' | 'relu', H = +p.hidden, g = rng(+p.seed)
    const mu = [0, 1].map(j => mean(raw.map(x => x[j]))), sd = [0, 1].map(j => std(raw.map(x => x[j])) || 1), z = (x: number[]) => x.map((v, j) => (v - mu[j]) / sd[j]), X = raw.map(z)
    const s1 = Math.sqrt(2 / (2 + H)), s2 = Math.sqrt(2 / (H + 1))
    const N: Net = { W1: range(H).map(() => [g.normal() * s1, g.normal() * s1]), b1: range(H).map(() => 0), w2: range(H).map(() => g.normal() * s2), b2: 0 }
    const E = +p.epochs, lr = +p.lr, every = Math.max(1, Math.floor(E / 32)), hist: XY[] = [[0, netLoss(N, X, y, kind)]]
    const accuracy = () => mean(X.map((x, i) => ((netForward(N, x, kind).p >= 0.5 ? 1 : 0) === y[i] ? 1 : 0)))
    const view = (): (PlanePanel | NetPanel)[] => [
      { kind: 'plane', title: 'What the network predicts', x: e.x, y: e.y, legend: classLegend(2), region: { ...regionGrid(e.x, e.y, (a, b) => (netForward(N, z([a, b]), kind).p >= 0.5 ? 1 : 0), 34, 24), o: 0.2 }, points: pts2scene(pts, (_, i) => ({ c: y[i] })) },
      { kind: 'net', title: 'Weights (thicker = larger)', layers: [['x', 'y'], range(H).map(j => `h${j + 1}`), ['p']], weights: [N.W1.map(w => w.slice()), [N.w2.slice()]] },
      { kind: 'plane', title: 'Log-loss', x: [0, E], y: [0, Math.max(0.75, hist[0][1]) * 1.05], xLabel: 'epoch', yLabel: 'loss', paths: [{ pts: hist.slice(), tone: 'accent', w: 2 }] },
    ]
    rec.f(() => ({ line: 1, note: `${H} hidden neuron(s), ${4 * H + 1} weights and biases, all random. Inputs are standardised first. Accuracy ${fmt(accuracy() * 100, 1)}%.${note}`, vars: { parameters: 4 * H + 1, loss: fmt(hist[0][1]) }, panels: view() }))
    for (let ep = 1; ep <= E; ep++) {
      const G = netGrad(N, X, y, kind)
      N.W1.forEach((w, j) => { w[0] -= lr * G.W1[j][0]; w[1] -= lr * G.W1[j][1]; N.b1[j] -= lr * G.b1[j]; N.w2[j] -= lr * G.w2[j] })
      N.b2 -= lr * G.b2
      if (ep <= 3 || ep % every === 0 || ep === E) {
        const L = netLoss(N, X, y, kind), a = accuracy(), v = Math.sqrt(G.w2.reduce((s, q) => s + q * q, G.b2 ** 2) + G.W1.flat().reduce((s, q) => s + q * q, 0) + G.b1.reduce((s, q) => s + q * q, 0))
        hist.push([ep, L])
        const k = ep, panels = rec.on ? view() : []
        rec.f(() => ({ line: k <= 3 ? 5 + k : 8, note: `Epoch ${k}: loss ${fmt(L)}, accuracy ${fmt(a * 100, 1)}%. The error flows back through the network and nudges every weight.`, vars: { epoch: k, loss: fmt(L), '|gradient|': fmt(v, 4), accuracy: `${fmt(a * 100, 1)}%` }, row: [k, fmt(L), `${fmt(a * 100, 1)}%`, fmt(v, 4)], panels }))
      }
    }
    const L = netLoss(N, X, y, kind), a = accuracy()
    return { headline: `Loss ${fmt(L)}, training accuracy ${fmt(a * 100, 1)}% with ${H} hidden neurons`, metrics: { loss: fmt(L, 4), accuracy: `${fmt(a * 100, 1)}%`, parameters: 4 * H + 1 }, columns: ['epoch', 'loss', 'accuracy', '|gradient|'] }
  },
  complexity: { time: 'O(epochs · n · weights)', space: 'O(weights)', note: 'Backpropagation costs about as much as two forward passes.', model: n => n, sizes: [100, 200, 400, 800], gen: (n, s) => moons(n, s, 0.15) },
}

// ============ Bias² + variance + noise ============
export const bvd: Algo = {
  id: 'bvd',
  name: 'Bias² + variance + noise, measured',
  topics: ['M012'],
  data: 'none',
  params: [
    { key: 'n', label: 'Points per dataset', type: 'range', min: 14, max: 60, step: 2, default: 20 },
    { key: 'sigma', label: 'Noise σ', type: 'range', min: 0.1, max: 1.5, step: 0.1, default: 0.7 },
    { key: 'maxDeg', label: 'Highest degree', type: 'range', min: 3, max: 10, step: 1, default: 8 },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 1 },
  ],
  presets: [{ id: 'w', name: '200 datasets from one curve', make: () => null }],
  code: [
    'f(x) = 2 sin(x) + 0.3 x                     # the truth, known only in a simulation',
    'for degree in 0 .. max_degree:',
    '    for r in range(200): y = f(x) + noise; fit; store predictions',
    '    bias2    = mean((average prediction - f)²)',
    '    variance = mean(spread of the 200 predictions)',
    'expected error = bias2 + variance + sigma²',
  ],
  run(_d, p, rec) {
    const g = rng(+p.seed), n = +p.n, s = +p.sigma, R = 200, x = range(n).map(i => (6 * i) / (n - 1)), u = x.map(v => v / 3 - 1), f = (v: number) => 2 * Math.sin(v) + 0.3 * v, F = x.map(f)
    const Y = range(R).map(() => F.map(v => v + g.normal() * s)), Y2 = range(R).map(() => F.map(v => v + g.normal() * s)), out: { d: number; b: number; v: number; e: number }[] = []
    rec.f(() => ({ line: 1, note: `The green curve is the truth. Each dataset is ${n} noisy looks at it (σ = ${s}). One of 200 is shown.`, panels: [{ kind: 'plane', x: [0, 6], y: [-3.5, 5], paths: [{ pts: sampleCurve([0, 6], f), tone: 'good', w: 2.5 }], points: x.map((v, i) => ({ x: v, y: Y[0][i], tone: 'c0' })) }] }))
    for (let d = 0; d <= +p.maxDeg; d++) {
      const A = u.map(v => polyRow(v, d)), fits = Y.map(y => lstsq(A, y)), P = fits.map(w => A.map(a => a.reduce((t, v, j) => t + v * w[j], 0)))
      const m = x.map((_, i) => mean(P.map(q => q[i]))), b = mean(m.map((v, i) => (v - F[i]) ** 2)), v = mean(x.map((_, i) => mean(P.map(q => (q[i] - m[i]) ** 2)))), er = mean(P.map((q, r) => mean(q.map((w, i) => (Y2[r][i] - w) ** 2))))
      out.push({ d, b, v, e: er })
      const o = out.slice(), line = (w: number[]) => sampleCurve([0, 6], t => polyRow(t / 3 - 1, d).reduce((a, q, j) => a + q * w[j], 0), 50), top = Math.max(1.5 * s * s, ...o.map(q => q.b + q.v + s * s)) * 1.05
      rec.f(() => ({ line: 5, note: `Degree ${d}: bias² ${fmt(b)}, variance ${fmt(v)}, noise ${fmt(s * s)}. Sum ${fmt(b + v + s * s)}; error measured on fresh data ${fmt(er)}. ${b > v ? 'Bias dominates: the curves agree with each other but miss the truth.' : 'Variance dominates: the average is right but single fits scatter.'}`, vars: { degree: d, 'bias²': fmt(b), variance: fmt(v), noise: fmt(s * s), 'measured error': fmt(er) }, row: [d, fmt(b), fmt(v), fmt(b + v + s * s), fmt(er)], panels: [
        { kind: 'plane', title: `15 fits of degree ${d}`, x: [0, 6], y: [-3.5, 5], legend: [{ tone: 'good', label: 'truth' }, { tone: 'c0', label: 'single fits' }, { tone: 'accent', label: 'average fit' }], paths: [...fits.slice(0, 15).map(w => ({ pts: line(w), tone: 'c0' as const, w: 1, o: 0.5 })), { pts: sampleCurve([0, 6], f), tone: 'good', w: 2.5 }, { pts: line(range(d + 1).map(j => mean(fits.map(w => w[j])))), tone: 'accent', w: 2.5, dash: true }] },
        { kind: 'plane', title: 'The trade-off', x: [0, +p.maxDeg], y: [0, top], xLabel: 'degree', yLabel: 'squared error', legend: [{ tone: 'c1', label: 'bias²' }, { tone: 'c0', label: 'variance' }, { tone: 'accent', label: 'total' }, { tone: 'muted', label: 'noise floor' }], lines: [{ x1: 0, y1: s * s, x2: +p.maxDeg, y2: s * s, tone: 'muted', dash: true }], paths: [{ pts: o.map(q => [q.d, q.b] as XY), tone: 'c1', w: 2 }, { pts: o.map(q => [q.d, q.v] as XY), tone: 'c0', w: 2 }, { pts: o.map(q => [q.d, q.b + q.v + s * s] as XY), tone: 'accent', w: 2.5 }], points: o.map(q => ({ x: q.d, y: q.b + q.v + s * s, tone: 'accent', r: 3 })) },
      ] }))
    }
    const best = out.reduce((a, b) => (b.b + b.v < a.b + a.v ? b : a))
    rec.f(() => ({ line: 6, note: `Degree ${best.d} balances the two. No model can go below the noise floor ${fmt(s * s)}.`, panels: [] }))
    return { headline: `Best degree ${best.d}: bias² ${fmt(best.b)} + variance ${fmt(best.v)} + noise ${fmt(s * s)}`, metrics: { 'best degree': best.d, total: fmt(best.b + best.v + s * s), measured: fmt(best.e) }, columns: ['degree', 'bias²', 'variance', 'sum + noise', 'measured'] }
  },
  complexity: { time: 'O(repeats · n · d²) per degree', space: 'O(repeats · n)', note: 'Needs many datasets, so it only works in a simulation.', model: n => n, sizes: [], gen: () => null },
}

// ============ Regression assumptions ============
/** Inverse normal CDF (Acklam's approximation, relative error below 1.2e-9). */
export function normInv(p: number): number {
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239], b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572]
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783], d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416]
  if (p < 0.02425) { const q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1) }
  if (p > 1 - 0.02425) return -normInv(1 - p)
  const q = p - 0.5, r = q * q
  return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
}
/** Complementary error function (Numerical Recipes, relative error below 1.2e-7). */
export function erfc(x: number): number {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z)
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
  return x >= 0 ? r : 2 - r
}
export const assumptions: Algo = {
  id: 'assumptions',
  name: 'Checking the assumptions with residuals',
  topics: ['M026'],
  data: 'points',
  params: [],
  presets: [
    { id: 'ok', name: 'All assumptions hold', make: s => linearish(60, s, 1.4, 1, 1) },
    { id: 'curve', name: 'Curved relationship', make: s => { const g = rng(s); return range(60).map(i => { const x = i / 8; return { x, y: +(0.35 * x * x + 1 + g.normal() * 0.9).toFixed(2) } }) } },
    { id: 'funnel', name: 'Funnel: spread grows', make: s => { const g = rng(s); return range(70).map(i => { const x = 0.5 + i / 9; return { x: +x.toFixed(2), y: +(1.4 * x + 1 + g.normal() * 0.42 * x).toFixed(2) } }) } },
    { id: 'auto', name: 'Errors that follow each other', make: s => { const g = rng(s); let u = 0; return range(60).map(i => { u = 0.85 * u + g.normal() * 0.6; const x = i / 8; return { x, y: +(1.4 * x + 1 + u).toFixed(2) } }) } },
    { id: 'heavy', name: 'Heavy tails (outliers)', make: s => linearish(60, s, 1.4, 1, 0.8, 3) },
  ],
  code: [
    'model = LinearRegression().fit(X, y);  e = y - model.predict(X)',
    '1 linearity:          e against fitted values shows no curve',
    '2 constant variance:  Breusch-Pagan p > 0.05',
    '3 independence:       Durbin-Watson close to 2',
    '4 normal errors:      Q-Q points on the line, Jarque-Bera p > 0.05',
  ],
  run(pts0: Pt[], _p, rec) {
    const pts = pts0.slice().sort((a, b) => a.x - b.x), n = pts.length, e = extent(pts), y = pts.map(q => q.y), A = pts.map(q => [1, q.x]), [b, w] = lstsq(A, y), fit = pts.map(q => b + w * q.x), res = y.map((v, i) => v - fit[i])
    const sse = res.reduce((s, v) => s + v * v, 0), ok = sse > 1e-10 * (1 + y.reduce((s, v) => s + v * v, 0)), fe = extent(fit.map((f, i) => ({ x: f, y: res[i] })))
    const resid = (extra: Partial<PlanePanel> = {}): PlanePanel => ({ kind: 'plane', title: 'Residuals against fitted values', x: fe.x, y: fe.y, xLabel: 'fitted value', yLabel: 'residual', lines: [{ x1: fe.x[0], y1: 0, x2: fe.x[1], y2: 0, tone: 'muted', dash: true }], points: fit.map((f, i) => ({ x: f, y: res[i], tone: 'c1' })), ...extra })
    rec.f(() => ({ line: 1, note: `Fit the line ŷ = ${fmt(w)}·x + ${fmt(b)} and keep the residuals (dashed).`, vars: { w: fmt(w), b: fmt(b), R2: fmt(r2score(y, fit)) }, panels: [{ kind: 'plane', x: e.x, y: e.y, lines: [...pts.map((q, i) => ({ x1: q.x, y1: q.y, x2: q.x, y2: fit[i], tone: 'muted' as const, dash: true, w: 1 })), { x1: e.x[0], y1: b + w * e.x[0], x2: e.x[1], y2: b + w * e.x[1], tone: 'accent', w: 2.5 }], points: pts2scene(pts, () => ({ c: -1, tone: 'c0' })) }] }))
    if (!ok) { rec.f(() => ({ line: 2, note: 'The line passes through every point, so there are no residuals to check.', panels: [resid()] })); return { headline: 'Perfect fit: nothing left to check', columns: ['check', 'statistic', 'p-value', 'verdict'] } }
    // linearity: does x² explain what the line left over? (partial F test, 1 and n-3 degrees of freedom)
    const mx = mean(pts.map(q => q.x)), sx = std(pts.map(q => q.x)) || 1, Q = pts.map(q => { const t = (q.x - mx) / sx; return [1, t, t * t] }), cq = lstsq(Q, y), sse2 = y.reduce((s, v, i) => s + (v - Q[i][0] * cq[0] - Q[i][1] * cq[1] - Q[i][2] * cq[2]) ** 2, 0)
    const F = n > 3 ? Math.max(0, (sse - sse2) / Math.max(1e-300, sse2 / (n - 3))) : 0, curved = F > 4
    rec.f(() => ({ line: 2, note: `Linearity: adding x² gives F = ${fmt(F, 2)} (above about 4 means a real curve). ${curved ? 'The gold trend bends, so a straight line is the wrong shape.' : 'The gold trend stays flat.'}`, vars: { 'F for x²': fmt(F, 2) }, row: ['linearity', `F ${fmt(F, 2)}`, '-', curved ? 'broken' : 'fine'], panels: [resid({ paths: [{ pts: pts.map((_, i) => [fit[i], Q[i][0] * cq[0] + Q[i][1] * cq[1] + Q[i][2] * cq[2] - fit[i]] as XY).sort((a, c) => a[0] - c[0]), tone: 'accent', w: 2.5 }] })] }))
    // Breusch-Pagan (Koenker's studentised version): n·R² of e² on x
    const e2 = res.map(v => v * v), [c0, c1] = lstsq(A, e2), LM = Math.max(0, n * r2score(e2, pts.map(q => c0 + c1 * q.x))), pBP = erfc(Math.sqrt(LM / 2)), band = pts.map(q => 2 * Math.sqrt(Math.max(0, c0 + c1 * q.x)))
    rec.f(() => ({ line: 3, note: `Constant variance: Breusch-Pagan LM = ${fmt(LM, 2)}, p = ${fmt(pBP, 4)}. ${pBP < 0.05 ? 'The spread changes along the line (a funnel), so standard errors are wrong.' : 'The spread looks even.'}`, vars: { LM: fmt(LM, 3), p: fmt(pBP, 4) }, row: ['constant variance', `LM ${fmt(LM, 2)}`, fmt(pBP, 4), pBP < 0.05 ? 'broken' : 'fine'], panels: [resid({ paths: [1, -1].map(s => ({ pts: fit.map((f, i) => [f, s * band[i]] as XY).sort((a, c) => a[0] - c[0]), tone: 'accent' as const, w: 2, dash: true })) })] }))
    const DW = res.slice(1).reduce((s, v, i) => s + (v - res[i]) ** 2, 0) / sse, dep = DW < 1.5 || DW > 2.5
    rec.f(() => ({ line: 4, note: `Independence: Durbin-Watson = ${fmt(DW, 2)}. ${DW < 1.5 ? 'Well below 2: neighbouring errors share a sign, as in time series.' : DW > 2.5 ? 'Well above 2: errors flip sign from one point to the next.' : 'Close to 2: neighbouring errors are unrelated.'}`, vars: { DW: fmt(DW, 3) }, row: ['independence', `DW ${fmt(DW, 2)}`, '-', dep ? 'broken' : 'fine'], panels: [{ kind: 'plane', title: 'Residuals in order of x', x: [0, n - 1], y: fe.y, xLabel: 'position', yLabel: 'residual', lines: [{ x1: 0, y1: 0, x2: n - 1, y2: 0, tone: 'muted', dash: true }], paths: [{ pts: res.map((v, i) => [i, v] as XY), tone: 'c1', w: 1.5 }], points: res.map((v, i) => ({ x: i, y: v, tone: 'c1', r: 3 })) }] }))
    const m = mean(res), s = std(res), skew = mean(res.map(v => ((v - m) / s) ** 3)), kurt = mean(res.map(v => ((v - m) / s) ** 4)), JB = (n / 6) * (skew ** 2 + (kurt - 3) ** 2 / 4), pJB = Math.exp(-JB / 2)
    const so = res.map(v => (v - m) / s).sort((a, c) => a - c), qq = so.map((v, i) => ({ x: normInv((i + 0.5) / n), y: v })), L = Math.max(2.5, ...so.map(Math.abs)) * 1.08
    rec.f(() => ({ line: 5, note: `Normal errors: skew ${fmt(skew, 2)}, kurtosis ${fmt(kurt, 2)} (a normal curve has 0 and 3). Jarque-Bera ${fmt(JB, 2)}, p = ${fmt(pJB, 4)}. ${pJB < 0.05 ? 'Points leave the line at the ends: heavy tails or outliers.' : 'The points follow the line.'}`, vars: { skew: fmt(skew, 3), kurtosis: fmt(kurt, 3), JB: fmt(JB, 3), p: fmt(pJB, 4) }, row: ['normal errors', `JB ${fmt(JB, 2)}`, fmt(pJB, 4), pJB < 0.05 ? 'broken' : 'fine'], panels: [{ kind: 'plane', title: 'Q-Q plot', x: [-3, 3], y: [-L, L], xLabel: 'normal quantile', yLabel: 'standardised residual', lines: [{ x1: -3, y1: -3, x2: 3, y2: 3, tone: 'accent', w: 2 }], points: qq.map(q => ({ ...q, tone: 'c1' })) }] }))
    const broken = [curved && 'linearity', pBP < 0.05 && 'constant variance', dep && 'independence', pJB < 0.05 && 'normal errors'].filter(Boolean)
    return { headline: broken.length ? `Broken: ${broken.join(', ')}` : 'All four checks pass', metrics: { LM: fmt(LM), 'p (BP)': fmt(pBP, 4), DW: fmt(DW), JB: fmt(JB), 'p (JB)': fmt(pJB, 4), 'F for x²': fmt(F) }, columns: ['check', 'statistic', 'p-value', 'verdict'] }
  },
  complexity: { time: 'O(n log n)', space: 'O(n)', note: 'One fit, then a few sums; sorting is only for the Q-Q plot.', model: n => n * Math.log2(n), sizes: [], gen: () => null },
}

// ============ Multi-output regression ============
export function multiData(seed: number) {
  const g = rng(seed)
  return range(80).map(() => { const x = +(g.next() * 6).toFixed(3), a = 2 * Math.sin(x) + 0.3 * x + g.normal() * 0.25, b = a * a * 0.6 - 1 + g.normal() * 0.25; return { x, a: +a.toFixed(3), b: +b.toFixed(3) } })
}
export const multiout: Algo = {
  id: 'multiout',
  name: 'Several outputs: separate models or a chain',
  topics: ['M036'],
  data: 'none',
  params: [{ key: 'base', label: 'Base model', type: 'select', default: 'tree', options: [{ value: 'tree', label: 'Decision tree (depth 3)' }, { value: 'linear', label: 'Linear regression' }] }, { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 1 }],
  presets: [{ id: 'm', name: 'Two targets that depend on each other', make: () => null }],
  code: [
    'Y has two columns: y1 and y2                      # Y.shape = (n, 2)',
    'separate: model1.fit(X, y1);  model2.fit(X, y2)    # MultiOutputRegressor',
    'chain:    model1.fit(X, y1)                        # RegressorChain',
    '          model2.fit([X, y1], y2)                  # y1 becomes a feature',
    '          at prediction time use the predicted y1',
    'compare R² on test rows',
  ],
  run(_d, p, rec) {
    const D = multiData(+p.seed), tr = D.slice(0, 50), te = D.slice(50)
    type M = (x: number[]) => number
    const fit = (X: number[][], y: number[]): M => { if (p.base === 'linear') { const w = lstsq(X.map(x => [1, ...x]), y); return x => x.reduce((s, v, j) => s + v * w[j + 1], w[0]) } const t = buildTree(X, y, { maxDepth: 3, criterion: 'mse' }); return x => predictTree(t, x) }
    const X = tr.map(d => [d.x]), m1 = fit(X, tr.map(d => d.a)), m2 = fit(X, tr.map(d => d.b)), mc = fit(tr.map(d => [d.x, d.a]), tr.map(d => d.b)), chain = (x: number) => mc([x, m1([x])])
    const R = { y1: r2score(te.map(d => d.a), te.map(d => m1([d.x]))), sep: r2score(te.map(d => d.b), te.map(d => m2([d.x]))), ch: r2score(te.map(d => d.b), te.map(d => chain(d.x))) }
    const ya = extent(D.map(d => ({ x: d.x, y: d.a }))), yb = extent(D.map(d => ({ x: d.x, y: d.b })))
    const pl = (key: 'a' | 'b', title: string, f?: (x: number) => number, tone: Tone = 'accent'): PlanePanel => ({ kind: 'plane', title, x: ya.x, y: key === 'a' ? ya.y : yb.y, xLabel: 'x', yLabel: key === 'a' ? 'y1' : 'y2', legend: [{ tone: 'c0', label: 'train' }, { tone: 'c1', label: 'test' }], paths: f ? [{ pts: sampleCurve(ya.x, f, 160), tone, w: 2.5 }] : [], points: [...tr.map(d => ({ x: d.x, y: d[key], tone: 'c0' as const, r: 3.5 })), ...te.map(d => ({ x: d.x, y: d[key], tone: 'c1' as const, r: 3.5 }))] })
    rec.f(() => ({ line: 1, note: 'One input x, two targets. In this made-up data y2 is built from y1, so knowing y1 should help with y2.', vars: { 'Y.shape': '(80, 2)', train: 50, test: 30 }, panels: [pl('a', 'Target y1'), pl('b', 'Target y2')] }))
    rec.f(() => ({ line: 2, note: `Separate models: each target gets its own fit. Test R² is ${fmt(R.y1)} for y1 and ${fmt(R.sep)} for y2.`, vars: { 'R² y1': fmt(R.y1), 'R² y2': fmt(R.sep) }, row: ['separate', fmt(R.y1), fmt(R.sep)], panels: [pl('a', 'Model for y1', x => m1([x])), pl('b', 'Separate model for y2', x => m2([x]))] }))
    rec.f(() => ({ line: 4, note: 'Chain: the model for y2 sees x and also y1 as an extra input column.', panels: [{ kind: 'plane', title: 'y2 against its new feature y1', x: ya.y, y: yb.y, xLabel: 'y1', yLabel: 'y2', points: tr.map(d => ({ x: d.a, y: d.b, tone: 'cyan' })) }] }))
    rec.f(() => ({ line: 5, note: `At prediction time the true y1 is unknown, so the predicted one is passed on. Test R² for y2 is ${fmt(R.ch)}.`, vars: { 'R² y2 (chain)': fmt(R.ch) }, row: ['chain', fmt(R.y1), fmt(R.ch)], panels: [pl('b', 'Chained model for y2', chain)] }))
    const same = Math.abs(R.ch - R.sep) < 1e-6
    rec.f(() => ({ line: 6, note: same ? 'With plain linear regression a chain changes nothing: the predicted y1 is itself a line in x, so it adds no new information.' : R.ch > R.sep ? 'The chain wins here because y2 is simpler as a function of y1 than of x.' : 'Here the chain does not help: errors in the predicted y1 leak into y2. Always compare both on held-out rows.', panels: [{ kind: 'bars', title: 'Test R² for y2', domain: [Math.min(0, R.sep, R.ch), 1], items: [{ label: 'separate', value: R.sep, tone: 'c0' }, { label: 'chain', value: R.ch, tone: 'accent' }] }] }))
    return { headline: `Test R² for y2: separate ${fmt(R.sep)}, chain ${fmt(R.ch)}`, metrics: { 'R² y1': fmt(R.y1, 4), separate: fmt(R.sep, 4), chain: fmt(R.ch, 4) }, columns: ['strategy', 'R² y1', 'R² y2'] }
  },
  complexity: { time: 'targets × cost(fit)', space: 'targets × model', note: 'Separate models can train in parallel; a chain cannot.', model: n => n, sizes: [], gen: () => null },
}

// ============ One-vs-rest and one-vs-one ============
export const ovr: Algo = {
  id: 'ovr',
  name: 'Many classes from two-class models',
  topics: ['M037'],
  data: 'labeled',
  params: [{ key: 'scheme', label: 'Strategy', type: 'select', default: 'ovr', options: [{ value: 'ovr', label: 'One-vs-rest (k models)' }, { value: 'ovo', label: 'One-vs-one (k(k-1)/2 models)' }] }],
  presets: [{ id: 'b3', name: 'Three classes', make: s => blobs(60, 3, s, 1) }, { id: 'b4', name: 'Four classes', make: s => blobs(72, 4, s, 0.9) }, { id: 'b2', name: 'Two classes', make: s => blobs(40, 2, s, 1.2) }],
  code: [
    'one-vs-rest: for c in classes: model[c].fit(X, y == c)',
    '             predict the class with the highest score',
    'one-vs-one:  for a < b: model[a,b].fit(rows of a and b only)',
    '             every model votes; most votes wins (scores break ties)',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), X = toXY(pts), y = labels(pts), k = Math.max(2, nClassesOf(pts)), n = X.length, dec = (w: number[], x: number[]) => w[0] + w[1] * x[0] + w[2] * x[1]
    const present = range(k).filter(c => y.includes(c)), models: { a: number; b: number; w: number[] }[] = []
    const show = (w: number[], a: number, b: number): PlanePanel => ({ kind: 'plane', title: b < 0 ? `Class ${a} against the rest` : `Class ${a} against class ${b}`, x: e.x, y: e.y, paths: [boundary(w, e.x, e.y)].filter(Boolean) as PPath[], points: pts.map((q, i) => { const on = b < 0 || y[i] === a || y[i] === b; return { x: q.x, y: q.y, c: b < 0 ? (y[i] === a ? a : -1) : on ? y[i] : -1, tone: b < 0 && y[i] !== a ? 'muted' : undefined, o: on ? 1 : 0.15 } }) })
    rec.f(() => ({ line: p.scheme === 'ovr' ? 1 : 3, note: `${present.length} classes, but logistic regression separates two. ${p.scheme === 'ovr' ? `Train ${present.length} yes/no models.` : `Train one model per pair: ${(present.length * (present.length - 1)) / 2}.`}`, vars: { classes: present.length }, panels: [{ kind: 'plane', x: e.x, y: e.y, legend: classLegend(k), points: pts2scene(pts) }] }))
    if (p.scheme === 'ovr') for (const c of present) models.push({ a: c, b: -1, w: logisticFit(X, y.map(v => (v === c ? 1 : 0))) })
    else for (const [q, a] of present.entries()) for (const b of present.slice(q + 1)) { const idx = range(n).filter(i => y[i] === a || y[i] === b); models.push({ a, b, w: logisticFit(idx.map(i => X[i]), idx.map(i => (y[i] === b ? 1 : 0))) }) }
    models.forEach((m, i) => { const acc = mean(range(n).filter(j => m.b < 0 || y[j] === m.a || y[j] === m.b).map(j => ((dec(m.w, X[j]) > 0) === (m.b < 0 ? y[j] === m.a : y[j] === m.b) ? 1 : 0))); rec.f(() => ({ line: p.scheme === 'ovr' ? 1 : 3, note: `Model ${i + 1}: ${m.b < 0 ? `"is it class ${m.a}?"` : `"class ${m.a} or class ${m.b}?" using only those rows`}. It gets ${fmt(acc * 100, 1)}% of its own question right.`, vars: { model: i + 1, w1: fmt(m.w[1]), w2: fmt(m.w[2]), b: fmt(m.w[0]) }, row: [i + 1, m.b < 0 ? `${m.a} vs rest` : `${m.a} vs ${m.b}`, `${fmt(acc * 100, 1)}%`], panels: [show(m.w, m.a, m.b)] })) })
    const predict = (x: number[]) => {
      if (p.scheme === 'ovr') return models[argmax(models.map(m => dec(m.w, x)))].a
      const v = new Array(k).fill(0), s = new Array(k).fill(0)
      for (const m of models) { const d = dec(m.w, x); v[d > 0 ? m.b : m.a]++; s[m.b] += d; s[m.a] -= d }
      return argmax(v.map((c, i) => (present.includes(i) ? c + s[i] / (3 * (Math.abs(s[i]) + 1)) : -1e9)))
    }
    const acc = mean(X.map((x, i) => (predict(x) === y[i] ? 1 : 0)))
    rec.f(() => ({ line: p.scheme === 'ovr' ? 2 : 4, note: `${p.scheme === 'ovr' ? 'Every point goes to the model with the highest score.' : 'Every pair model votes and the class with the most votes wins.'} Together they classify ${fmt(acc * 100, 1)}% of all points correctly.`, vars: { accuracy: `${fmt(acc * 100, 1)}%` }, panels: [{ kind: 'plane', title: 'Combined decision', x: e.x, y: e.y, legend: classLegend(k), region: { ...regionGrid(e.x, e.y, (a, b) => predict([a, b])), o: 0.2 }, points: pts2scene(pts) }] }))
    return { headline: `${models.length} two-class model(s), accuracy ${fmt(acc * 100, 1)}%`, metrics: { models: models.length, accuracy: `${fmt(acc * 100, 1)}%` }, columns: ['model', 'question', 'accuracy'] }
  },
  complexity: { time: 'k fits (one-vs-rest) or k(k−1)/2 smaller fits (one-vs-one)', space: 'O(models · d)', note: 'One-vs-one trains more models, each on fewer rows.', model: n => n, sizes: [200, 400, 800, 1600], gen: (n, s) => blobs(n, 3, s, 1) },
}

// ============ Choosing k ============
export function silhouetteOf(pts: Pt[], lab: number[], k: number): number {
  const n = pts.length, s: number[] = []
  for (let i = 0; i < n; i++) {
    const sum = new Array(k).fill(0), cnt = new Array(k).fill(0)
    for (let j = 0; j < n; j++) if (j !== i) { sum[lab[j]] += Math.sqrt(dist2(pts[i].x, pts[i].y, pts[j].x, pts[j].y)); cnt[lab[j]]++ }
    if (!cnt[lab[i]]) { s.push(0); continue }
    const a = sum[lab[i]] / cnt[lab[i]], b = Math.min(...range(k).filter(c => c !== lab[i] && cnt[c]).map(c => sum[c] / cnt[c]))
    s.push(Number.isFinite(b) && Math.max(a, b) > 1e-12 ? (b - a) / Math.max(a, b) : 0)
  }
  return mean(s)
}
export const elbow: Algo = {
  id: 'elbow',
  name: 'Choosing k: elbow and silhouette',
  topics: ['M060', 'M057'],
  data: 'points',
  params: [{ key: 'maxK', label: 'Largest k to try', type: 'range', min: 3, max: 10, step: 1, default: 8 }],
  presets: [{ id: 'b4', name: 'Four blobs', make: s => blobs(72, 4, s, 0.6, false) }, { id: 'b3', name: 'Three wide blobs', make: s => blobs(60, 3, s, 1.1, false) }, { id: 'none', name: 'No clusters at all', make: s => { const g = rng(s); return range(60).map(() => ({ x: +(g.next() * 8 - 4).toFixed(2), y: +(g.next() * 6 - 3).toFixed(2) })) } }],
  code: [
    'for k in 1 .. max_k:',
    '    km = KMeans(k, n_init=10).fit(X)',
    '    inertia[k] = km.inertia_                      # always falls',
    '    sil[k] = silhouette_score(X, km.labels_)      # needs k >= 2',
    'choose k at the bend of inertia and the peak of silhouette',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), K = Math.min(+p.maxK, new Set(pts.map(q => `${q.x},${q.y}`)).size, pts.length - 1), I: XY[] = [], S: XY[] = []
    for (let k = 1; k <= Math.max(1, K); k++) {
      const f = kmeansFit(pts, k, 30)
      I.push([k, f.inertia]); if (k > 1) S.push([k, silhouetteOf(pts, f.lab, k)])
      const i = I.slice(), s = S.slice(), si = k > 1 ? S[S.length - 1][1] : null
      rec.f(() => ({ line: k > 1 ? 4 : 3, note: `k = ${k}: inertia ${fmt(f.inertia, 2)}${si === null ? '. Silhouette needs at least two clusters.' : `, silhouette ${fmt(si)}.`}`, vars: { k, inertia: fmt(f.inertia, 2), silhouette: si === null ? '-' : fmt(si) }, row: [k, fmt(f.inertia, 2), si === null ? '-' : fmt(si)], panels: [{ kind: 'plane', title: `Clusters for k = ${k}`, x: e.x, y: e.y, points: [...pts.map((q, j) => ({ x: q.x, y: q.y, c: f.lab[j] })), ...f.C.map((c, j) => ({ x: c[0], y: c[1], c: j, r: 9, ring: 'ink' as const }))] }, { kind: 'plane', title: 'Inertia (look for the bend)', x: [0.5, Math.max(2, K) + 0.5], y: [0, I[0][1] * 1.05 || 1], xLabel: 'k', yLabel: 'inertia', paths: [{ pts: i, tone: 'c0', w: 2 }], points: i.map(([x, y]) => ({ x, y, tone: 'c0', r: 4 })) }, { kind: 'plane', title: 'Silhouette (look for the peak)', x: [0.5, Math.max(2, K) + 0.5], y: [Math.min(0, ...s.map(q => q[1])), 1], xLabel: 'k', yLabel: 'silhouette', paths: [{ pts: s, tone: 'accent', w: 2 }], points: s.map(([x, y]) => ({ x, y, tone: 'accent', r: 4 })) }] }))
    }
    if (!S.length) return { headline: 'Too few different points to compare values of k', columns: ['k', 'inertia', 'silhouette'] }
    const best = S.reduce((a, b) => (b[1] > a[1] ? b : a))
    rec.f(() => ({ line: 5, note: `The silhouette peaks at k = ${best[0]} (${fmt(best[1])}). ${best[1] < 0.45 ? 'That is a low peak: the data may have no clear clusters at all.' : 'Inertia bends near the same place, so the two agree.'}`, panels: [] }))
    return { headline: `Best k by silhouette: ${best[0]} (${fmt(best[1])})`, metrics: { 'best k': best[0], silhouette: fmt(best[1]) }, columns: ['k', 'inertia', 'silhouette'] }
  },
  complexity: { time: 'O(k_max · n² ) for silhouette', space: 'O(n)', note: 'Silhouette compares all pairs of points, so sample it on big data.', model: n => n * n, sizes: [100, 200, 400], gen: (n, s) => blobs(n, 4, s, 0.6, false) },
}

// ============ Singular value decomposition ============
/** One-sided Jacobi SVD: A = U · diag(S) · Vᵀ with singular values in falling order. */
export function svdOf(A: number[][]): { U: number[][]; S: number[]; V: number[][] } {
  const m = A.length, n = A[0].length, U = A.map(r => r.slice()), V = range(n).map(i => range(n).map(j => (i === j ? 1 : 0)))
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0
    for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
      let a = 0, b = 0, c = 0
      for (let i = 0; i < m; i++) { a += U[i][p] ** 2; b += U[i][q] ** 2; c += U[i][p] * U[i][q] }
      if (Math.abs(c) <= 1e-15 * Math.sqrt(a * b) || c === 0) continue
      off = Math.max(off, Math.abs(c) / (Math.sqrt(a * b) || 1))
      const z = (b - a) / (2 * c), t = (z >= 0 ? 1 : -1) / (Math.abs(z) + Math.sqrt(1 + z * z)), cs = 1 / Math.sqrt(1 + t * t), sn = cs * t
      for (const M of [U, V]) for (const r of M) { const x = r[p]; r[p] = cs * x - sn * r[q]; r[q] = sn * x + cs * r[q] }
    }
    if (off < 1e-14) break
  }
  const S = range(n).map(j => Math.sqrt(U.reduce((s, r) => s + r[j] ** 2, 0))), ord = range(n).sort((a, b) => S[b] - S[a])
  return { U: U.map(r => ord.map(j => (S[j] > 1e-12 ? r[j] / S[j] : 0))), S: ord.map(j => S[j]), V: V.map(r => ord.map(j => r[j])) }
}
export function svdImage(name: string): number[][] {
  const N = 12, g = rng(4)
  return range(N).map(i => range(N).map(j => {
    const x = (j - 5.5) / 5.5, y = (i - 5.5) / 5.5
    if (name === 'cross') return Math.abs(Math.abs(x) - Math.abs(y)) < 0.13 ? 1 : 0.05
    if (name === 'plaid') return +(0.5 + 0.28 * Math.sin(j * 1.1) + 0.22 * Math.cos(i * 0.9)).toFixed(3)
    if (name === 'noise') return +Math.min(1, Math.max(0, 0.5 * Math.exp(-(x * x) * 2) * Math.exp(-(y * y) * 2) * 2 + g.normal() * 0.12)).toFixed(3)
    const d = Math.hypot(x, y), eye = Math.hypot(Math.abs(x) - 0.36, y + 0.28) < 0.17, mouth = Math.abs(Math.hypot(x, y - 0.02) - 0.55) < 0.1 && y > 0.22
    return eye || mouth ? 0.05 : d < 1.02 ? 0.95 : 0.15
  }))
}
export const svd: Algo = {
  id: 'svd',
  name: 'SVD: rebuild a picture from a few layers',
  topics: ['M062'],
  data: 'none',
  params: [{ key: 'img', label: 'Picture (12 × 12 numbers)', type: 'select', default: 'face', options: [{ value: 'face', label: 'Face' }, { value: 'cross', label: 'Cross' }, { value: 'plaid', label: 'Plaid (truly rank 2)' }, { value: 'noise', label: 'Smooth blob with noise' }] }, { key: 'rank', label: 'Layers to keep', type: 'range', min: 1, max: 12, step: 1, default: 6 }],
  presets: [{ id: 'i', name: 'Small pictures', make: () => null }],
  code: [
    'U, s, Vt = np.linalg.svd(A)',
    'layer_i = s[i] * outer(U[:, i], Vt[i])      # each layer is rank 1',
    'A_k = layer_0 + ... + layer_{k-1}           # best rank-k copy of A',
    'error = sqrt(sum of the dropped s²)         # Eckart-Young theorem',
    'numbers stored: k * (rows + cols + 1) instead of rows * cols',
  ],
  run(_d, p, rec) {
    const A = svdImage(String(p.img)), n = A.length, { U, S, V } = svdOf(A), tot = S.reduce((s, v) => s + v * v, 0), R = A.map(r => r.map(() => 0))
    const heat = (M: number[][], title: string): HeatPanel => ({ kind: 'heat', title, rows: range(n).map(String), cols: range(n).map(String), values: M.map(r => r.slice()), domain: [0, 1], texts: M.map(r => r.map(() => '')) })
    const bars = (k: number): BarsPanel => ({ kind: 'bars', title: 'Singular values', items: S.map((s, i) => ({ label: `s${i + 1}`, value: s, tone: i < k ? 'accent' : 'muted' })) })
    rec.f(() => ({ line: 1, note: `The picture is a matrix A of ${n} × ${n} numbers. SVD writes it as a sum of ${S.filter(s => s > 1e-9).length} simple layers, strongest first.`, vars: { rank: S.filter(s => s > 1e-9).length }, panels: [heat(A, 'Original A'), bars(0)] }))
    for (let k = 1; k <= +p.rank; k++) {
      const layer = A.map((r, i) => r.map((_, j) => S[k - 1] * U[i][k - 1] * V[j][k - 1]))
      layer.forEach((r, i) => r.forEach((v, j) => { R[i][j] += v }))
      const err = Math.sqrt(S.slice(k).reduce((s, v) => s + v * v, 0)), en = S.slice(0, k).reduce((s, v) => s + v * v, 0) / tot, real = Math.sqrt(A.reduce((s, r, i) => s + r.reduce((t, v, j) => t + (v - R[i][j]) ** 2, 0), 0)), m = Math.max(...layer.flat().map(Math.abs)), hR = heat(R, `Sum of ${k} layer${k > 1 ? 's' : ''}`)
      rec.f(() => ({ line: 3, note: `Add layer ${k} (strength ${fmt(S[k - 1], 2)}). The copy now holds ${fmt(en * 100, 1)}% of the energy. Error by formula ${fmt(err)}, measured ${fmt(real)}.`, vars: { k, s_k: fmt(S[k - 1]), energy: `${fmt(en * 100, 2)}%`, error: fmt(err) }, row: [k, fmt(S[k - 1]), `${fmt(en * 100, 2)}%`, fmt(err), `${k * (2 * n + 1)} / ${n * n}`], panels: [hR, { ...heat(layer, `Layer ${k} alone`), scale: 'div', domain: [-m, m] }, bars(k)] }))
    }
    const k = +p.rank, err = Math.sqrt(S.slice(k).reduce((s, v) => s + v * v, 0))
    rec.f(() => ({ line: 5, note: `${k} layers need ${k * (2 * n + 1)} numbers instead of ${n * n}. ${k * (2 * n + 1) < n * n ? 'On a 1000 × 1000 photo the saving is far larger.' : 'On such a tiny picture that saves nothing; on a 1000 × 1000 photo it would.'}`, panels: [heat(A, 'Original A'), heat(R, `Rank-${k} copy`)] }))
    return { headline: `Rank ${k} keeps ${fmt((100 * S.slice(0, k).reduce((s, v) => s + v * v, 0)) / tot, 1)}% of the energy, error ${fmt(err)}`, metrics: { s1: fmt(S[0], 4), s2: fmt(S[1], 4), error: fmt(err, 4) }, columns: ['layers', 'singular value', 'energy', 'error', 'numbers stored'] }
  },
  complexity: { time: 'O(m · n · min(m, n))', space: 'O(m · n)', note: 'TruncatedSVD finds only the top k layers and is much cheaper: about O(m · n · k).', model: n => n ** 3, sizes: [], gen: () => null },
}

// ============ LIME: a local straight line ============
export const limeModel = (x: number, y: number) => sigmoid(3 * Math.sin(1.4 * x) - 2 * y + 0.5 * x * y)
export const limeSample = (seed: number, c: number[]) => { const g = rng(seed); return range(300).map(() => [c[0] + g.normal() * 1.5, c[1] + g.normal() * 1.5]) }
export const lime: Algo = {
  id: 'lime',
  name: 'LIME: explain one prediction with a local line',
  topics: ['M074'],
  data: 'none',
  params: [
    { key: 'x0', label: 'Point to explain: x', type: 'range', min: -3, max: 3, step: 0.1, default: 0.6 },
    { key: 'y0', label: 'Point to explain: y', type: 'range', min: -3, max: 3, step: 0.1, default: 0.4 },
    { key: 'width', label: 'Neighbourhood width', type: 'range', min: 0.2, max: 3, step: 0.1, default: 0.7 },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 2 },
  ],
  presets: [{ id: 'f', name: 'A curved black-box model', make: () => null }],
  code: [
    'x0 = the point to explain',
    'Z = 300 random points around x0',
    'p = black_box.predict_proba(Z)              # only predictions are needed',
    'weight = exp(-distance(Z, x0)² / width²)     # near points count more',
    'line = Ridge(alpha=1).fit(Z, p, sample_weight=weight)',
    'explanation = line.coef_                     # true only near x0',
  ],
  run(_d, p, rec) {
    const c = [+p.x0, +p.y0], wd = +p.width, dom: XY = [-3.5, 3.5], Z = limeSample(+p.seed, c), P = Z.map(q => limeModel(q[0], q[1])), W = Z.map(q => Math.exp(-dist2(q[0], q[1], c[0], c[1]) / wd ** 2)), p0 = limeModel(c[0], c[1])
    const base = (extra: Partial<PlanePanel> = {}): PlanePanel => ({ kind: 'plane', x: dom, y: dom, legend: classLegend(2, ['model says 0', 'model says 1']), region: { ...regionGrid(dom, dom, (a, b) => (limeModel(a, b) >= 0.5 ? 1 : 0)), o: 0.2 }, points: [{ x: c[0], y: c[1], tone: 'ink', ring: 'accent', r: 8, label: 'x0' }], ...extra })
    rec.f(() => ({ line: 1, note: `The model has a wavy boundary we pretend not to know. It gives x0 the probability ${fmt(p0)}. Which feature drives that?`, vars: { 'f(x0)': fmt(p0) }, panels: [base()] }))
    rec.f(() => ({ line: 3, note: 'Sample 300 points around x0 and ask the model about each. Colour shows its answer.', panels: [base({ points: [...Z.map((q, i) => ({ x: q[0], y: q[1], c: P[i] >= 0.5 ? 1 : 0, r: 3, o: 0.8 })), { x: c[0], y: c[1], tone: 'ink', ring: 'accent', r: 8 }] })] }))
    rec.f(() => ({ line: 4, note: `Weight each point by closeness. Beyond about ${fmt(2 * wd, 1)} units it hardly counts (tiny dots).`, vars: { 'effective points': fmt(W.reduce((a, b) => a + b, 0) ** 2 / W.reduce((a, b) => a + b * b, 0), 1) }, panels: [base({ points: [...Z.map((q, i) => ({ x: q[0], y: q[1], c: P[i] >= 0.5 ? 1 : 0, r: 1 + 5 * W[i], o: 0.25 + 0.75 * W[i] })), { x: c[0], y: c[1], tone: 'ink', ring: 'accent', r: 8 }] })] }))
    const sw = W.map(Math.sqrt), sumW = W.reduce((a, b) => a + b, 0), mz = [0, 1].map(j => Z.reduce((s, q, i) => s + W[i] * q[j], 0) / sumW), mp = P.reduce((s, q, i) => s + W[i] * q, 0) / sumW
    const coef = lstsq(Z.map((q, i) => q.map((v, j) => sw[i] * (v - mz[j]))), P.map((q, i) => sw[i] * (q - mp)), 1, false), b0 = mp - coef[0] * mz[0] - coef[1] * mz[1]
    const h = 1e-5, grad = [(limeModel(c[0] + h, c[1]) - limeModel(c[0] - h, c[1])) / (2 * h), (limeModel(c[0], c[1] + h) - limeModel(c[0], c[1] - h)) / (2 * h)]
    const line = boundary([b0, coef[0], coef[1]], dom, dom, 0.5)
    rec.f(() => ({ line: 5, note: `Weighted ridge regression gives p ≈ ${fmt(b0)} + ${fmt(coef[0])}·x + ${fmt(coef[1])}·y. Its 0.5 line touches the real boundary only near x0.`, vars: { 'coef x': fmt(coef[0]), 'coef y': fmt(coef[1]), intercept: fmt(b0) }, row: ['LIME line', fmt(coef[0]), fmt(coef[1])], panels: [base({ paths: line ? [line] : [], circles: [{ cx: c[0], cy: c[1], r: wd, tone: 'accent', dash: true }] })] }))
    rec.f(() => ({ line: 6, note: `Around x0, raising ${Math.abs(coef[0]) > Math.abs(coef[1]) ? 'x' : 'y'} moves the probability most. The exact slopes at x0 are (${fmt(grad[0])}, ${fmt(grad[1])}). A wider neighbourhood blurs them, so change the width and check that the story stays the same.`, row: ['true slope', fmt(grad[0]), fmt(grad[1])], panels: [{ kind: 'bars', title: 'Local effect on the probability', items: [{ label: 'x (LIME)', value: coef[0], tone: 'accent' }, { label: 'x (true)', value: grad[0], tone: 'muted' }, { label: 'y (LIME)', value: coef[1], tone: 'accent' }, { label: 'y (true)', value: grad[1], tone: 'muted' }] }] }))
    return { headline: `Near x0: effect of x ${fmt(coef[0])}, effect of y ${fmt(coef[1])}`, metrics: { 'coef x': fmt(coef[0], 4), 'coef y': fmt(coef[1], 4), 'f(x0)': fmt(p0) }, columns: ['source', 'x', 'y'] }
  },
  complexity: { time: 'O(samples · (cost(predict) + d²))', space: 'O(samples · d)', note: 'Works for any model, because it only needs predictions.', model: n => n, sizes: [], gen: () => null },
}

// ============ Split conformal prediction ============
export const conformal: Algo = {
  id: 'conformal',
  name: 'Conformal prediction intervals',
  topics: ['M084'],
  data: 'points',
  params: [{ key: 'alpha', label: 'Allowed miss rate α', type: 'range', min: 0.02, max: 0.5, step: 0.02, default: 0.1 }, { key: 'model', label: 'Model', type: 'select', default: 'line', options: [{ value: 'line', label: 'Straight line' }, { value: 'cubic', label: 'Cubic curve' }] }, { key: 'seed', label: 'Split seed', type: 'range', min: 1, max: 99, step: 1, default: 1 }],
  presets: [{ id: 'line', name: 'Noisy line, 150 points', make: s => linearish(150, s, 1.2, 1, 1.2) }, { id: 'wave', name: 'Wave (the line is a bad model)', make: s => wave(150, s) }],
  code: [
    'split the rows: fit / calibration / test',
    'model.fit(X_fit, y_fit)',
    'scores = |y_cal - model.predict(X_cal)|',
    'q = the ceil((m + 1) * (1 - alpha))-th smallest score',
    'interval(x) = [predict(x) - q, predict(x) + q]',
    'coverage = share of test points inside            # at least 1 - alpha on average',
  ],
  run(pts: Pt[], p, rec) {
    const g = rng(+p.seed), e = extent(pts, 0.15), idx = g.shuffle(range(pts.length)), a = Math.max(2, Math.round(pts.length * 0.4)), m = Math.max(1, Math.round(pts.length * 0.3)), at = (s: number[]) => s.map(i => pts[i]), fit = at(idx.slice(0, a)), cal = at(idx.slice(a, a + m)), te = at(idx.slice(a + m))
    const deg = p.model === 'cubic' ? Math.min(3, fit.length - 1) : 1, u = (x: number) => (2 * (x - e.x[0])) / (e.x[1] - e.x[0]) - 1, w = lstsq(fit.map(q => polyRow(u(q.x), deg)), fit.map(q => q.y)), f = (x: number) => polyRow(u(x), deg).reduce((s, v, j) => s + v * w[j], 0)
    const sc = cal.map(q => Math.abs(q.y - f(q.x))).sort((x, y) => x - y), rank = Math.ceil((sc.length + 1) * (1 - +p.alpha) - 1e-9), all = rank > sc.length, q = sc[Math.min(rank, sc.length) - 1]
    const curve = sampleCurve(e.x, f, 60), dots = (S: Pt[], tone: Tone) => S.map(v => ({ x: v.x, y: v.y, tone, r: 3.5 }))
    rec.f(() => ({ line: 2, note: `Fit the model on ${fit.length} points only. ${cal.length} are kept to measure its errors and ${te.length} to test the promise.`, vars: { fit: fit.length, calibration: cal.length, test: te.length }, panels: [{ kind: 'plane', x: e.x, y: e.y, legend: [{ tone: 'c0', label: 'fit' }, { tone: 'c2', label: 'calibration' }], paths: [{ pts: curve, tone: 'accent', w: 2.5 }], points: [...dots(fit, 'c0'), ...dots(cal, 'c2')] }] }))
    rec.f(() => ({ line: 4, note: all ? `With ${sc.length} calibration points and α = ${p.alpha} no finite interval is guaranteed; the largest error is used instead. Add data or raise α.` : `Sort the ${sc.length} calibration errors and take number ${rank}: q = ${fmt(q)}.`, vars: { rank, q: fmt(q) }, row: ['q', fmt(q)], panels: [{ kind: 'plane', title: 'Sorted calibration errors', x: [0, sc.length + 1], y: [0, sc[sc.length - 1] * 1.1 || 1], xLabel: 'rank', yLabel: '|error|', lines: [{ x1: 0, y1: q, x2: sc.length + 1, y2: q, tone: 'accent', dash: true, w: 2 }], points: sc.map((v, i) => ({ x: i + 1, y: v, tone: i + 1 === rank ? 'accent' : 'c2', r: i + 1 === rank ? 7 : 3.5 })) }] }))
    const inn = te.filter(v => Math.abs(v.y - f(v.x)) <= q).length, cov = te.length ? inn / te.length : 1
    rec.f(() => ({ line: 6, note: `Every prediction becomes "ŷ ± ${fmt(q, 2)}". ${inn} of ${te.length} test points fall inside: ${fmt(cov * 100, 1)}%, against a target of ${fmt(100 - 100 * +p.alpha, 0)}%. Single splits wobble around the target; the guarantee is an average.`, vars: { coverage: `${fmt(cov * 100, 1)}%`, width: fmt(2 * q) }, row: ['coverage', `${fmt(cov * 100, 1)}%`], panels: [{ kind: 'plane', x: e.x, y: e.y, legend: [{ tone: 'good', label: 'inside' }, { tone: 'bad', label: 'outside' }], paths: [{ pts: [...curve.map(([x, y]) => [x, y + q] as XY), ...curve.slice().reverse().map(([x, y]) => [x, y - q] as XY)], tone: 'accent', fill: true, o: 0.18, w: 0 }, { pts: curve, tone: 'accent', w: 2.5 }], points: te.map(v => ({ x: v.x, y: v.y, tone: Math.abs(v.y - f(v.x)) <= q ? 'good' : 'bad', r: 4 })) }] }))
    return { headline: `Interval ± ${fmt(q, 2)} covers ${fmt(cov * 100, 1)}% of the test points`, metrics: { q: fmt(q), coverage: `${fmt(cov * 100, 1)}%`, target: `${fmt(100 - 100 * +p.alpha, 0)}%` }, columns: ['quantity', 'value'] }
  },
  complexity: { time: 'one fit + O(m log m)', space: 'O(m)', note: 'm = calibration points. Nothing is retrained.', model: n => n * Math.log2(n), sizes: [], gen: () => null },
}

// ============ Concept drift ============
export const cdrift: Algo = {
  id: 'cdrift',
  name: 'Concept drift: the rule itself changes',
  topics: ['M078'],
  data: 'none',
  params: [
    { key: 'type', label: 'What happens at t = 300', type: 'select', default: 'sudden', options: [{ value: 'sudden', label: 'The rule changes at once' }, { value: 'gradual', label: 'The rule changes over 200 steps' }, { value: 'none', label: 'Nothing changes' }] },
    { key: 'fix', label: 'When drift is detected', type: 'select', default: 'yes', options: [{ value: 'yes', label: 'Retrain on the newest rows' }, { value: 'no', label: 'Do nothing' }] },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 3 },
  ],
  presets: [{ id: 's', name: 'A stream of 700 labelled rows', make: () => null }],
  code: [
    'model.fit(first 100 rows)',
    'for t in stream:',
    '    error = model.predict(x_t) != y_t           # the true label arrives later',
    '    p = running error rate;  s = sqrt(p (1 - p) / n)',
    '    after 100 rows: remember the lowest p + s',
    '    if p + s >= p_min + 3 * s_min: DRIFT        # DDM rule (warning at 2)',
    '        collect 80 new rows, refit, restart the counters',
  ],
  run(_d, p, rec) {
    const g = rng(+p.seed), T = 700, C0 = 300
    const S = range(T).map(t => { const x = g.next() * 4 - 2, y = g.next() * 4 - 2, pn = p.type === 'none' || t < C0 ? 0 : p.type === 'sudden' ? 1 : Math.min(1, (t - C0) / 200), fresh = g.next() < pn, lab = (fresh ? x - y > 0 : x + y > 0) ? 1 : 0; return { x, y, l: g.next() < 0.05 ? 1 - lab : lab } })
    const fitOn = (a: number, b: number) => logisticFit(S.slice(a, b).map(q => [q.x, q.y]), S.slice(a, b).map(q => q.l))
    let w = fitOn(0, 100), n = 0, err = 0, pm = Infinity, sm = Infinity, wait = -1, det = -1, warned = false
    const roll: XY[] = [], hits: number[] = [], events: { t: number; what: string; tone: Tone }[] = []
    const D: XY = [-2, 2], plane = (a: number, b: number, title: string): PlanePanel => ({ kind: 'plane', title, x: D, y: D, legend: classLegend(2), region: { ...regionGrid(D, D, (u, v) => (logisticProba(w, [u, v]) >= 0.5 ? 1 : 0), 24, 18), o: 0.2 }, points: S.slice(a, b).map(q => ({ x: q.x, y: q.y, c: q.l, r: 3.5 })) })
    const acc = (): PlanePanel => ({ kind: 'plane', title: 'Accuracy over the last 50 rows', x: [100, T], y: [0, 1.02], xLabel: 'time t', yLabel: 'accuracy', paths: [{ pts: roll.slice(), tone: 'accent', w: 2.5 }], lines: events.map(v => ({ x1: v.t, y1: 0, x2: v.t, y2: 1.02, tone: v.tone, dash: true, w: 2 })) })
    rec.f(() => ({ line: 1, note: 'The model learns from the first 100 rows, where the rule is "class 1 if x + y > 0". Then it goes live.', vars: { w1: fmt(w[1]), w2: fmt(w[2]) }, panels: [plane(0, 100, 'Training rows and the learned rule')] }))
    for (let t = 100; t < T; t++) {
      const bad = (logisticProba(w, [S[t].x, S[t].y]) >= 0.5 ? 1 : 0) !== S[t].l ? 1 : 0
      hits.push(1 - bad); n++; err += bad
      if (hits.length >= 20) roll.push([t, mean(hits.slice(-50))])
      const q = err / n, s = Math.sqrt((q * (1 - q)) / n)
      if (wait < 0 && n >= 100) { // a short warm-up keeps an early lucky streak from setting an impossible target
        if (q + s < pm + sm && q > 0) { pm = q; sm = s }
        if (!warned && q + s >= pm + 2 * sm && q + s < pm + 3 * sm) warned = true
        if (q + s >= pm + 3 * sm && (det < 0 || p.fix === 'yes')) {
          if (det < 0) det = t
          events.push({ t, what: 'drift', tone: 'bad' }); wait = p.fix === 'yes' ? 80 : -1
          const a = acc(), b = plane(t - 50, t, 'The last 50 rows against the old rule'), pp = pm, ss = sm
          rec.f(() => ({ line: 6, note: `t = ${t}: the running error ${fmt(q)} + ${fmt(s)} passed the limit ${fmt(pp + 3 * ss)}. Drift detected.${p.type !== 'none' ? ` The rule changed at t = ${C0}, so detection took ${t - C0} rows.` : ' Nothing really changed: this is a false alarm.'}`, vars: { t, 'error rate': fmt(q), limit: fmt(pp + 3 * ss) }, row: [t, 'drift detected', fmt(q)], panels: [a, b] }))
        }
      }
      if (wait > 0 && --wait === 0) {
        w = fitOn(t - 79, t + 1); n = 0; err = 0; pm = Infinity; sm = Infinity; wait = -1; warned = false
        events.push({ t, what: 'retrained', tone: 'good' })
        const a = acc(), b = plane(t - 79, t + 1, 'New rule learned from the newest 80 rows')
        rec.f(() => ({ line: 7, note: `t = ${t}: retrained on the newest 80 rows. The boundary turns to match the new rule.`, vars: { t, w1: fmt(w[1]), w2: fmt(w[2]) }, row: [t, 'retrained', '-'], panels: [a, b] }))
      } else if ((t + 1) % 50 === 0) { const a = acc(), b = plane(t - 49, t + 1, 'The newest 50 rows'), r = roll[roll.length - 1]?.[1] ?? 1; rec.f(() => ({ line: 4, note: `t = ${t}: accuracy over the last 50 rows is ${fmt(r * 100, 0)}%.`, vars: { t, 'error rate': fmt(q), 'recent accuracy': `${fmt(r * 100, 0)}%` }, row: [t, 'check', fmt(q)], panels: [a, b] })) }
    }
    const before = mean(hits.slice(0, 200)), end = mean(hits.slice(-100))
    rec.f(() => ({ line: 2, note: p.type === 'none' ? 'With a stable rule the accuracy stays level.' : `The inputs x and y kept the same distribution all along, so a test on the inputs (KS) would stay silent. Only the link from x to y changed, and only labels reveal that.`, panels: [acc()] }))
    return { headline: `Accuracy ${fmt(before * 100, 1)}% before t = ${C0}, ${fmt(end * 100, 1)}% at the end`, metrics: { 'detected at': det < 0 ? 'never' : det, before: `${fmt(before * 100, 1)}%`, end: `${fmt(end * 100, 1)}%` }, columns: ['t', 'event', 'running error'] }
  },
  complexity: { time: 'O(1) per row to monitor', space: 'O(1)', note: 'The detector stores four numbers. Retraining is the only expensive step.', model: n => n, sizes: [], gen: () => null },
}
