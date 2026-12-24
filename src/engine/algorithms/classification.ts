import { blobs, moons, rings, twoClassOverlap, xor } from '../datasets'
import { argmax, dist2, extent, mean, r, range, regionGrid, rng, sigmoid, variance } from '../math'
import { autoScaler, binaryLabels, buildTree, labels, linearScores, logisticFit, logisticProba, nClassesOf, predictTree, SCALE_NOTE, softmaxFit, softmaxOf, toXY, type TreeNode } from '../models'
import { boundary, classLegend, fmt, plus, pts2scene } from '../scene'
import { FAINT, type Algo, type PlanePanel, type PPath, type Pt, type XY } from '../types'
import { toVisualTree } from './regression'

// ============ Logistic regression ============
export const logreg: Algo = {
  id: 'logreg',
  name: 'Logistic regression',
  topics: ['M038', 'M037', 'M008', 'M003'],
  data: 'labeled',
  params: [
    { key: 'lr', label: 'Learning rate', type: 'range', min: 0.01, max: 2, step: 0.01, default: 0.5 },
    { key: 'epochs', label: 'Epochs', type: 'range', min: 5, max: 400, step: 5, default: 150 },
    { key: 'C', label: 'C (inverse L2 strength)', type: 'range', min: 0.01, max: 10, step: 0.01, default: 1 },
  ],
  presets: [
    { id: 'overlap', name: 'Two overlapping classes', make: s => twoClassOverlap(50, s) },
    { id: 'blobs', name: 'Separable blobs', make: s => blobs(40, 2, s, 0.8) },
    { id: 'moons', name: 'Moons (a line cannot fit)', make: s => moons(60, s) },
  ],
  code: [
    'w, b = zeros(d), 0.0',
    'for epoch in range(epochs):',
    '    p = sigmoid(X @ w + b)              # P(y = 1 | x)',
    '    loss = -mean(y*log(p) + (1-y)*log(1-p)) + ||w||² / (2·C·n)',
    '    w -= lr * (X.T @ (p - y) / n + w / (C·n))',
    '    b -= lr * mean(p - y)',
    'predict: 1 if p >= 0.5 else 0          # boundary is the line p = 0.5',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), X = toXY(pts), { y, note: classNote } = binaryLabels(pts), n = X.length
    const sc = autoScaler(X), Z = X.map(sc.apply)
    let wz = [0, 0, 0], w = [0, 0, 0] // weights on the scaled features, and the same model in original units
    const l2 = 1 / (+p.C * n)
    const loss = () => -mean(X.map((x, i) => { const q = Math.min(1 - 1e-9, Math.max(1e-9, logisticProba(w, x))); return y[i] * Math.log(q) + (1 - y[i]) * Math.log(1 - q) }))
    const hist: XY[] = []
    const scene = (): PlanePanel => {
      const b = boundary(w, e.x, e.y)
      return { kind: 'plane', x: e.x, y: e.y, legend: classLegend(2), region: { ...regionGrid(e.x, e.y, (a, c) => (logisticProba(w, [a, c]) >= 0.5 ? 1 : 0)), o: 0.16 }, paths: [b, boundary(w, e.x, e.y, Math.log(0.8 / 0.2), 'muted', true), boundary(w, e.x, e.y, Math.log(0.2 / 0.8), 'muted', true)].filter(Boolean) as PPath[], points: pts2scene(pts, (_, i) => ({ c: y[i] })) }
    }
    rec.f(() => ({ line: 1, note: `All weights start at zero, so every point gets probability 0.5.${classNote}${sc.on ? SCALE_NOTE : ''}`, vars: { w1: 0, w2: 0, b: 0 }, panels: [scene()] }))
    const E = +p.epochs, every = Math.max(1, Math.floor(E / 40))
    for (let ep = 0; ep < E; ep++) {
      const g = [0, 0, 0]
      for (let i = 0; i < n; i++) { const err = logisticProba(wz, Z[i]) - y[i]; g[0] += err; g[1] += err * Z[i][0]; g[2] += err * Z[i][1] }
      wz = [wz[0] - +p.lr * (g[0] / n), wz[1] - +p.lr * (g[1] / n + l2 * wz[1]), wz[2] - +p.lr * (g[2] / n + l2 * wz[2])]
      w = sc.unscale(wz)
      const L = loss()
      hist.push([ep + 1, L])
      if (ep < 3 || ep % every === 0 || ep === E - 1) {
        const ww = w.slice(), h = hist.slice(), ee = ep
        const acc = mean(X.map((x, i) => ((logisticProba(ww, x) >= 0.5 ? 1 : 0) === y[i] ? 1 : 0)))
        rec.f(() => ({ line: ee < 3 ? 3 + ee : 5, note: `Epoch ${ee + 1}: log-loss ${fmt(L)}, accuracy ${fmt(acc * 100, 1)}%. Dashed lines mark p = 0.2 and p = 0.8.`, vars: { epoch: ee + 1, w1: fmt(ww[1]), w2: fmt(ww[2]), b: fmt(ww[0]), loss: fmt(L) }, row: [ee + 1, fmt(ww[1]), fmt(ww[2]), fmt(ww[0]), fmt(L), `${fmt(acc * 100, 1)}%`], panels: [scene(), { kind: 'plane', title: 'Log-loss', x: [0, E], y: [0, Math.max(0.75, ...h.map(q => q[1]))], xLabel: 'epoch', yLabel: 'loss', paths: [{ pts: h, tone: 'accent', w: 2 }] }] }))
      }
    }
    const acc = mean(X.map((x, i) => ((logisticProba(w, x) >= 0.5 ? 1 : 0) === y[i] ? 1 : 0)))
    const best = sc.unscale(logisticFit(Z, y, { C: +p.C }))
    rec.f(() => ({ line: 5, note: `The exact optimum, which LogisticRegression(C=${p.C})${sc.on ? ' on standardised features' : ''} returns, is w = (${fmt(best[1])}, ${fmt(best[2])}), b = ${fmt(best[0])}. Gradient descent is at (${fmt(w[1])}, ${fmt(w[2])}), ${fmt(w[0])}. More epochs close the gap.`, vars: { 'w1 (exact)': fmt(best[1]), 'w2 (exact)': fmt(best[2]), 'b (exact)': fmt(best[0]), 'w1 (GD)': fmt(w[1]), 'w2 (GD)': fmt(w[2]), 'b (GD)': fmt(w[0]) }, panels: [] }))
    rec.f(() => ({ line: 7, note: `Final boundary: ${fmt(w[1])}·x ${plus(w[2])}·y ${plus(w[0])} = 0.`, panels: [scene(), { kind: 'plane', title: 'The sigmoid squashes any score into (0, 1)', x: [-6, 6], y: [0, 1], xLabel: 'z = w·x + b', yLabel: 'p', paths: [{ pts: range(61).map(i => [-6 + i * 0.2, sigmoid(-6 + i * 0.2)] as XY), tone: 'accent', w: 2 }], points: X.slice(0, 40).map((x, i) => { const z = w[0] + w[1] * x[0] + w[2] * x[1]; return { x: Math.max(-6, Math.min(6, z)), y: sigmoid(z), c: y[i], r: 3 } }) }] }))
    return { headline: `Accuracy ${fmt(acc * 100, 1)}% with log-loss ${fmt(loss())}`, metrics: { accuracy: `${fmt(acc * 100, 1)}%`, 'log-loss': fmt(loss()), w1: fmt(w[1]), w2: fmt(w[2]), b: fmt(w[0]), 'exact w1': fmt(best[1]), 'exact w2': fmt(best[2]), 'exact b': fmt(best[0]) }, columns: ['epoch', 'w1', 'w2', 'b', 'loss', 'accuracy'] }
  },
  complexity: { time: 'O(epochs · n · d)', space: 'O(n · d)', note: 'Same shape as linear regression, with a sigmoid on top.', model: n => n, sizes: [1000, 2000, 4000, 8000, 16000], gen: (n, s) => twoClassOverlap(n, s) },
}

// ============ Softmax regression ============
export const softmax: Algo = {
  id: 'softmax',
  name: 'Softmax (multinomial) regression',
  topics: ['M039', 'M037'],
  data: 'labeled',
  params: [
    { key: 'lr', label: 'Learning rate', type: 'range', min: 0.05, max: 2, step: 0.05, default: 0.5 },
    { key: 'epochs', label: 'Epochs', type: 'range', min: 5, max: 300, step: 5, default: 100 },
  ],
  presets: [{ id: 'b3', name: 'Three classes', make: s => blobs(60, 3, s, 0.9) }, { id: 'b4', name: 'Four classes', make: s => blobs(64, 4, s, 0.8) }],
  code: [
    'W = zeros(k, d);  b = zeros(k)',
    'for epoch in range(epochs):',
    '    Z = X @ W.T + b                       # one score per class',
    '    P = exp(Z) / exp(Z).sum(axis=1)       # softmax',
    '    loss = -mean(log P[i, y_i])           # cross-entropy',
    '    W -= lr * ((P - Y_onehot).T @ X / n + W / (C * n))   # small L2 pull',
    'predict: argmax_k P[k]',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), X = toXY(pts), y = labels(pts), n = X.length, k = nClassesOf(pts)
    const sc = autoScaler(X), S = X.map(sc.apply)
    const W = range(k).map(() => [0, 0, 0])
    const probs = (x0: number[]) => { const x = sc.apply(x0), z = W.map(w => w[0] + w[1] * x[0] + w[2] * x[1]); const m = Math.max(...z); const ex = z.map(v => Math.exp(v - m)); const s = ex.reduce((a, b) => a + b, 0); return ex.map(v => v / s) }
    const loss = () => -mean(X.map((x, i) => Math.log(Math.max(1e-12, probs(x)[y[i]]))))
    const E = +p.epochs, every = Math.max(1, Math.floor(E / 35))
    const scene = (hi = -1): PlanePanel => ({ kind: 'plane', x: e.x, y: e.y, legend: classLegend(k), region: { ...regionGrid(e.x, e.y, (a, c) => argmax(probs([a, c]))), o: 0.16 }, points: pts2scene(pts, (_, i) => ({ ring: i === hi ? 'accent' : undefined, r: i === hi ? 7 : 4 })) })
    rec.f(() => ({ line: 1, note: `All weights start at zero, so each of the ${k} classes gets the same probability.${sc.on ? SCALE_NOTE : ''}`, vars: { k }, panels: [scene(0)] }))
    for (let ep = 0; ep < E; ep++) {
      const G = range(k).map(() => [0, 0, 0])
      for (let i = 0; i < n; i++) { const P = probs(X[i]); for (let c = 0; c < k; c++) { const err = P[c] - (y[i] === c ? 1 : 0); G[c][0] += err; G[c][1] += err * S[i][0]; G[c][2] += err * S[i][1] } }
      for (let c = 0; c < k; c++) for (let j = 0; j < 3; j++) W[c][j] -= (+p.lr * (G[c][j] + (j ? W[c][j] : 0))) / n
      if (ep % every === 0 || ep === E - 1) {
        const L = loss(), P0 = probs(X[0]), ee = ep
        const acc = mean(X.map((x, i) => (argmax(probs(x)) === y[i] ? 1 : 0)))
        rec.f(() => ({ line: 6, note: `Epoch ${ee + 1}: cross-entropy ${fmt(L)}, accuracy ${fmt(acc * 100, 1)}%. Bars show the softmax output for the ringed point.`, vars: { epoch: ee + 1, loss: fmt(L) }, row: [ee + 1, fmt(L), `${fmt(acc * 100, 1)}%`], panels: [scene(0), { kind: 'bars', title: `P(class | point 0), true class ${y[0]}`, domain: [0, 1], items: P0.map((v, c) => ({ label: `class ${c}`, value: v, tone: (['c0', 'c1', 'c2', 'c3', 'c4'] as const)[c % 5], hi: c === y[0] })) }] }))
      }
    }
    const acc = mean(X.map((x, i) => (argmax(probs(x)) === y[i] ? 1 : 0)))
    const best = softmaxFit(S, y, k), bestLoss = -mean(S.map((x, i) => Math.log(Math.max(1e-300, softmaxOf(linearScores(best, x))[y[i]]))))
    rec.f(() => ({ line: 7, note: `The exact optimum (LogisticRegression with C = 1) has cross-entropy ${fmt(bestLoss)}. Gradient descent reached ${fmt(loss())}.`, vars: { 'loss (GD)': fmt(loss()), 'loss (exact)': fmt(bestLoss) }, panels: [scene(0)] }))
    return { headline: `${k} classes, accuracy ${fmt(acc * 100, 1)}%`, metrics: { accuracy: `${fmt(acc * 100, 1)}%`, 'cross-entropy': fmt(loss()), 'exact cross-entropy': fmt(bestLoss) }, columns: ['epoch', 'loss', 'accuracy'] }
  },
  complexity: { time: 'O(epochs · n · d · k)', space: 'O(k · d)', note: 'One weight vector per class.', model: n => n, sizes: [1000, 2000, 4000, 8000], gen: (n, s) => blobs(n, 3, s) },
}

// ============ KNN ============
export const knn: Algo = {
  id: 'knn',
  name: 'K-nearest neighbours',
  topics: ['M040'],
  data: 'labeled',
  params: [
    { key: 'k', label: 'k', type: 'range', min: 1, max: 15, step: 1, default: 5 },
    { key: 'qx', label: 'Query x', type: 'range', fit: 'x', min: -5, max: 5, step: 0.1, default: 0.3 },
    { key: 'qy', label: 'Query y', type: 'range', fit: 'y', min: -5, max: 5, step: 0.1, default: 0.2 },
  ],
  presets: [{ id: 'b3', name: 'Three classes', make: s => blobs(36, 3, s, 1.1) }, { id: 'moons', name: 'Moons', make: s => moons(50, s) }],
  code: [
    'def predict(x_query, k):',
    '    d = [distance(x_query, x) for x in X_train]',
    '    nearest = argsort(d)[:k]',
    '    votes = Counter(y_train[nearest])',
    '    return votes.most_common(1)[0][0]',
  ],
  run(pts: Pt[], p, rec) {
    const k = Math.min(+p.k, pts.length), q = [+p.qx, +p.qy], e = extent([...pts, { x: q[0], y: q[1] }]), nc = nClassesOf(pts)
    const d = pts.map(pt => Math.sqrt(dist2(pt.x, pt.y, q[0], q[1])))
    const order = range(pts.length).sort((a, b) => d[a] - d[b])
    const base = (extra: Partial<PlanePanel>, hi: number[] = []): PlanePanel => ({ kind: 'plane', x: e.x, y: e.y, legend: classLegend(nc), points: [...pts2scene(pts, (_, i) => ({ ring: hi.includes(i) ? 'accent' : undefined, r: hi.includes(i) ? 6 : 4 })), { x: q[0], y: q[1], tone: 'ink', r: 7, label: 'query', ring: 'accent' }], ...extra })
    rec.f(() => ({ line: 1, note: `A new point arrives at (${q[0]}, ${q[1]}). KNN stores the data and does all its work now, at prediction time.`, panels: [base({})] }))
    order.slice(0, Math.min(10, pts.length)).forEach((i, rank) => {
      rec.f(() => ({ line: 2, note: `Distance to point ${i} (class ${pts[i].label}) is ${fmt(d[i], 3)}${rank < k ? ` — rank ${rank + 1}, inside the k = ${k} nearest` : ''}.`, vars: { i, 'd(i)': fmt(d[i], 3), rank: rank + 1 }, row: [rank + 1, i, pts[i].label ?? 0, fmt(d[i], 3), rank < k ? 'yes' : ''], panels: [base({ lines: [{ x1: q[0], y1: q[1], x2: pts[i].x, y2: pts[i].y, tone: rank < k ? 'accent' : 'muted', dash: rank >= k }] }, [i])] }))
    })
    const near = order.slice(0, k)
    const votes = range(nc).map(c => near.filter(i => pts[i].label === c).length)
    const win = argmax(votes)
    rec.f(() => ({ line: 4, note: `Votes among the ${k} nearest: ${votes.map((v, c) => `class ${c}: ${v}`).join(', ')}. Prediction: class ${win}.`, vars: { prediction: win }, panels: [base({ circles: [{ cx: q[0], cy: q[1], r: d[near[near.length - 1]], tone: 'accent', dash: true }], lines: near.map(i => ({ x1: q[0], y1: q[1], x2: pts[i].x, y2: pts[i].y, tone: 'accent' as const, w: 1.5 })) }, near), { kind: 'bars', title: 'Votes', items: votes.map((v, c) => ({ label: `class ${c}`, value: v, tone: (['c0', 'c1', 'c2', 'c3', 'c4'] as const)[c % 5], hi: c === win })) }] }))
    const pred = (a: number, b: number) => { const nn = range(pts.length).sort((x1, x2) => dist2(pts[x1].x, pts[x1].y, a, b) - dist2(pts[x2].x, pts[x2].y, a, b)).slice(0, k); const v = range(nc).map(c => nn.filter(i => pts[i].label === c).length); return argmax(v) }
    rec.f(() => ({ line: 5, note: `Repeating this for every location draws the decision regions. Small k gives jagged regions; large k smooths them.`, panels: [base({ region: { ...regionGrid(e.x, e.y, pred, 30, 22), o: 0.18 } })] }))
    return { headline: `Query (${q[0]}, ${q[1]}) → class ${win}`, metrics: { prediction: win, k }, columns: ['rank', 'point', 'class', 'distance', 'in top k'] }
  },
  complexity: { time: 'O(1) to fit, O(n · d) per prediction', space: 'O(n · d)', note: 'All the cost moves to prediction time.', model: n => n, sizes: [2000, 4000, 8000, 16000, 32000], gen: (n, s) => blobs(n, 3, s) },
}

// ============ Gaussian Naive Bayes ============
export const gnb: Algo = {
  id: 'gnb',
  name: 'Gaussian Naive Bayes',
  topics: ['M041'],
  data: 'labeled',
  params: [{ key: 'qx', label: 'Query x', type: 'range', fit: 'x', min: -5, max: 5, step: 0.1, default: 0 }, { key: 'qy', label: 'Query y', type: 'range', fit: 'y', min: -5, max: 5, step: 0.1, default: 0 }],
  presets: [{ id: 'b2', name: 'Two classes', make: s => twoClassOverlap(50, s) }, { id: 'b3', name: 'Three classes', make: s => blobs(45, 3, s, 1) }],
  code: [
    'for c in classes:',
    '    prior[c] = mean(y == c)',
    '    mu[c], var[c] = X[y == c].mean(0), X[y == c].var(0)',
    'def predict(x):',
    '    log_post[c] = log prior[c] + Σ_j log N(x_j | mu[c,j], var[c,j])',
    '    return argmax(log_post)               # features assumed independent',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), k = nClassesOf(pts), q = [+p.qx, +p.qy]
    const smooth = 1e-9 * Math.max(variance(pts.map(t => t.x)), variance(pts.map(t => t.y))) || 1e-9 // GaussianNB's var_smoothing
    const st = range(k).map(c => { const m = pts.filter(t => t.label === c); return { prior: m.length / pts.length, mx: mean(m.map(t => t.x)), my: mean(m.map(t => t.y)), vx: variance(m.map(t => t.x)) + smooth, vy: variance(m.map(t => t.y)) + smooth } })
    const logN = (v: number, mu: number, s2: number) => -0.5 * Math.log(2 * Math.PI * s2) - ((v - mu) ** 2) / (2 * s2)
    const lp = (x: number, y: number) => st.map(s => Math.log(s.prior) + logN(x, s.mx, s.vx) + logN(y, s.my, s.vy))
    const ellipse = (s: (typeof st)[number], c: number, m: number): PPath => ({ pts: range(49).map(i => { const a = (i / 48) * Math.PI * 2; return [s.mx + m * Math.sqrt(s.vx) * Math.cos(a), s.my + m * Math.sqrt(s.vy) * Math.sin(a)] as XY }), tone: (['c0', 'c1', 'c2', 'c3', 'c4'] as const)[c % 5], w: 1.5, dash: m > 1 })
    st.forEach((s, c) => rec.f(() => ({ line: 3, note: `Class ${c}: prior ${fmt(s.prior)}, mean (${fmt(s.mx, 2)}, ${fmt(s.my, 2)}), variances (${fmt(s.vx, 2)}, ${fmt(s.vy, 2)}). Ellipses show 1 and 2 standard deviations.`, vars: { c, prior: fmt(s.prior), mu: `(${fmt(s.mx, 2)}, ${fmt(s.my, 2)})`, var: `(${fmt(s.vx, 2)}, ${fmt(s.vy, 2)})` }, row: [c, fmt(s.prior), fmt(s.mx, 2), fmt(s.my, 2), fmt(s.vx, 2), fmt(s.vy, 2)], panels: [{ kind: 'plane', x: e.x, y: e.y, legend: classLegend(k), paths: st.slice(0, c + 1).flatMap((s2, cc) => [ellipse(s2, cc, 1), ellipse(s2, cc, 2)]), points: pts2scene(pts, t => ({ o: t.label === c ? 1 : 0.3 })) }] })))
    const L = lp(q[0], q[1]), mx = Math.max(...L), post = L.map(v => Math.exp(v - mx)), sp = post.reduce((a, b) => a + b, 0)
    const win = argmax(L)
    rec.f(() => ({ line: 5, note: `For the query point the log-posteriors are ${L.map(v => fmt(v, 2)).join(', ')}. Normalised, class ${win} wins with ${fmt((post[win] / sp) * 100, 1)}%.`, vars: Object.fromEntries(L.map((v, c) => [`log_post[${c}]`, fmt(v, 3)])), panels: [{ kind: 'plane', x: e.x, y: e.y, legend: classLegend(k), region: { ...regionGrid(e.x, e.y, (a, b) => argmax(lp(a, b))), o: 0.16 }, paths: st.flatMap((s2, cc) => [ellipse(s2, cc, 1)]), points: [...pts2scene(pts), { x: q[0], y: q[1], tone: 'ink', r: 7, ring: 'accent', label: 'query' }] }, { kind: 'bars', title: 'Posterior P(class | x)', domain: [0, 1], items: post.map((v, c) => ({ label: `class ${c}`, value: v / sp, tone: (['c0', 'c1', 'c2', 'c3', 'c4'] as const)[c % 5], hi: c === win })) }] }))
    const acc = mean(pts.map(t => (argmax(lp(t.x, t.y)) === t.label ? 1 : 0)))
    return { headline: `Query → class ${win}; training accuracy ${fmt(acc * 100, 1)}%`, metrics: { accuracy: `${fmt(acc * 100, 1)}%` }, columns: ['class', 'prior', 'μx', 'μy', 'σ²x', 'σ²y'] }
  },
  complexity: { time: 'O(n · d) to fit, O(k · d) per prediction', space: 'O(k · d)', note: 'Just counts, means and variances: one of the fastest models there is.', model: n => n, sizes: [4000, 8000, 16000, 32000], gen: (n, s) => blobs(n, 3, s) },
}

// ============ Multinomial NB (text) ============
const DOCS: [string, number][] = [
  ['win cash prize now', 1], ['free prize claim now', 1], ['cheap loans win big', 1], ['urgent claim your free cash', 1],
  ['meeting at noon tomorrow', 0], ['lunch with the team', 0], ['project review meeting notes', 0], ['can we move lunch to noon', 0], ['notes from the review', 0],
]
export const mnb: Algo = {
  id: 'mnb',
  name: 'Multinomial Naive Bayes (spam filter)',
  topics: ['M042'],
  data: 'none',
  params: [
    { key: 'text', label: 'Message to classify', type: 'text', default: 'claim your free lunch prize' },
    { key: 'alpha', label: 'Laplace alpha', type: 'range', min: 0.1, max: 3, step: 0.1, default: 1 },
  ],
  presets: [{ id: 'spam', name: 'Nine tiny emails', make: () => null }],
  code: [
    'counts = CountVectorizer().fit_transform(docs)     # word counts',
    'prior[c] = docs of class c / all docs',
    'P(w | c) = (count(w, c) + alpha) / (total(c) + alpha * V)',
    'score[c] = log prior[c] + Σ_words log P(w | c)',
    'predict = argmax(score)',
  ],
  run(_d, p, rec) {
    const a = +p.alpha
    const tok = (s: string) => s.toLowerCase().split(/[^a-z]+/).filter(Boolean)
    const vocab = Array.from(new Set(DOCS.flatMap(([d]) => tok(d)))).sort()
    const cnt = [0, 1].map(c => vocab.map(w => DOCS.filter(([, y]) => y === c).reduce((s, [d]) => s + tok(d).filter(t => t === w).length, 0)))
    const tot = cnt.map(row => row.reduce((s, v) => s + v, 0))
    const prior = [0, 1].map(c => DOCS.filter(([, y]) => y === c).length / DOCS.length)
    rec.f(() => ({ line: 1, note: `${DOCS.length} training emails turned into word counts over a ${vocab.length}-word vocabulary.`, panels: [{ kind: 'heat', title: 'Word counts per class', rows: ['ham', 'spam'], cols: vocab, values: cnt, scale: 'seq', fmt: 0 }] }))
    rec.f(() => ({ line: 2, note: `Priors: ham ${fmt(prior[0])}, spam ${fmt(prior[1])}.`, vars: { 'prior[ham]': fmt(prior[0]), 'prior[spam]': fmt(prior[1]) }, panels: [] }))
    const words = tok(String(p.text))
    const score = [Math.log(prior[0]), Math.log(prior[1])]
    words.forEach(w => {
      const j = vocab.indexOf(w)
      if (j < 0) {
        rec.f(() => ({ line: 1, note: `"${w}" never appears in the training emails, so CountVectorizer drops it and the scores stay the same.`, vars: { word: w }, row: [w, 'not in vocabulary', 'not in vocabulary', fmt(score[0], 2), fmt(score[1], 2)], panels: [] }))
        return
      }
      const pw = [0, 1].map(c => (cnt[c][j] + a) / (tot[c] + a * vocab.length))
      score[0] += Math.log(pw[0]); score[1] += Math.log(pw[1])
      const s0 = score[0], s1 = score[1]
      rec.f(() => ({ line: 4, note: `"${w}": P(w|ham) = ${fmt(pw[0], 4)}, P(w|spam) = ${fmt(pw[1], 4)}.${cnt[0][j] === 0 || cnt[1][j] === 0 ? ` It never occurs in ${cnt[0][j] === 0 ? 'ham' : 'spam'}: only smoothing keeps that probability above zero.` : ''}`, vars: { word: w, 'P(w|ham)': fmt(pw[0], 4), 'P(w|spam)': fmt(pw[1], 4), 'score[ham]': fmt(s0, 3), 'score[spam]': fmt(s1, 3) }, row: [w, fmt(pw[0], 4), fmt(pw[1], 4), fmt(s0, 2), fmt(s1, 2)], panels: [{ kind: 'bars', title: 'Running log-score', items: [{ label: 'ham', value: s0, tone: 'c0' }, { label: 'spam', value: s1, tone: 'c1' }] }] }))
    })
    const m = Math.max(...score), pr = score.map(v => Math.exp(v - m)), z = pr[0] + pr[1]
    const lab = score[1] > score[0] ? 'spam' : 'ham'
    rec.f(() => ({ line: 5, note: `Prediction: ${lab} (P(spam) = ${fmt(pr[1] / z, 3)}).`, panels: [{ kind: 'bars', title: 'Posterior', domain: [0, 1], items: [{ label: 'ham', value: pr[0] / z, tone: 'c0', hi: lab === 'ham' }, { label: 'spam', value: pr[1] / z, tone: 'c1', hi: lab === 'spam' }] }] }))
    return { headline: `"${p.text}" → ${lab} (P(spam) = ${fmt(pr[1] / z, 3)})`, metrics: { 'P(spam)': fmt(pr[1] / z, 3) }, columns: ['word', 'P(w|ham)', 'P(w|spam)', 'score ham', 'score spam'] }
  },
  complexity: { time: 'O(total words) to fit and to predict', space: 'O(k · V)', note: 'Fitting counts words once; predicting adds one log-probability per word.', model: n => n, sizes: [], gen: () => null },
}

// ============ Decision-tree classification ============
export const dtree: Algo = {
  id: 'dtree',
  name: 'Decision-tree classifier',
  topics: ['M043'],
  data: 'labeled',
  params: [
    { key: 'depth', label: 'max_depth', type: 'range', min: 1, max: 6, step: 1, default: 3 },
    { key: 'criterion', label: 'Criterion', type: 'select', default: 'gini', options: [{ value: 'gini', label: 'Gini impurity' }, { value: 'entropy', label: 'Entropy' }] },
    { key: 'minLeaf', label: 'min_samples_leaf', type: 'range', min: 1, max: 10, step: 1, default: 2 },
  ],
  presets: [{ id: 'b3', name: 'Three classes', make: s => blobs(45, 3, s, 1) }, { id: 'xor', name: 'XOR pattern', make: s => xor(60, s) }, { id: 'moons', name: 'Moons', make: s => moons(60, s) }],
  code: [
    'def grow(node, depth):',
    '    if depth == max_depth or node is pure: leaf (majority class)',
    '    for feature in (x, y):',
    '        for t in midpoints of sorted values:',
    '            gain = impurity(node) - weighted impurity(children)',
    '    split on the (feature, t) with the largest gain',
    '    grow(left, depth + 1); grow(right, depth + 1)',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), X = toXY(pts), y = labels(pts), k = nClassesOf(pts)
    const opts = { maxDepth: +p.depth, minLeaf: +p.minLeaf, criterion: p.criterion as 'gini' | 'entropy', nClasses: k }
    const full = buildTree(X, y, opts)
    const order: TreeNode[] = []
    const q: TreeNode[] = [full]
    while (q.length) { const nd = q.shift() as TreeNode; order.push(nd); if (nd.left) q.push(nd.left, nd.right as TreeNode) }
    const grown = new Set<string>()
    const prune = (nd: TreeNode): TreeNode => (grown.has(nd.id) && nd.left ? { ...nd, left: prune(nd.left), right: prune(nd.right as TreeNode) } : { ...nd, left: undefined, right: undefined, feat: undefined, thr: undefined })
    const boxes: Record<string, { x1: number; x2: number; y1: number; y2: number }> = {}
    const walk = (nd: TreeNode, b: { x1: number; x2: number; y1: number; y2: number }) => { boxes[nd.id] = b; if (nd.left) { const t = nd.thr as number; walk(nd.left, nd.feat === 0 ? { ...b, x2: t } : { ...b, y2: t }); walk(nd.right as TreeNode, nd.feat === 0 ? { ...b, x1: t } : { ...b, y1: t }) } }
    walk(full, { x1: e.x[0], x2: e.x[1], y1: e.y[0], y2: e.y[1] })
    const draw = (t: TreeNode, active: string) => [
      { kind: 'plane' as const, x: e.x, y: e.y, legend: classLegend(k), region: { ...regionGrid(e.x, e.y, (a, b) => predictTree(t, [a, b])), o: 0.16 }, rects: [{ ...boxes[active], tone: 'accent' as const, w: 2 }], points: pts2scene(pts) },
      { kind: 'tree' as const, nodes: toVisualTree(t, nd => `class ${nd.value}`, ['x', 'y'], active) },
    ]
    rec.f(() => ({ line: 1, note: `The root holds all ${pts.length} points (${p.criterion} = ${fmt(full.impurity)}).`, panels: draw(prune(full), 'r') }))
    for (const nd of order) {
      if (!nd.left) continue
      grown.add(nd.id)
      const L = nd.left, R = nd.right as TreeNode
      const gain = nd.impurity - (L.n * L.impurity + R.n * R.impurity) / nd.n
      const t = prune(full)
      rec.f(() => ({ line: 6, note: `Node ${nd.id}: best split is ${nd.feat === 0 ? 'x' : 'y'} ≤ ${fmt(nd.thr as number, 2)}, ${p.criterion} gain ${fmt(gain)} (children: ${fmt(L.impurity)} and ${fmt(R.impurity)}).`, vars: { node: nd.id, depth: nd.depth, n: nd.n, impurity: fmt(nd.impurity), gain: fmt(gain) }, row: [nd.id, nd.n, `${nd.feat === 0 ? 'x' : 'y'} ≤ ${fmt(nd.thr as number, 2)}`, fmt(nd.impurity), fmt(gain)], panels: draw(t, nd.id) }))
    }
    const acc = mean(pts.map((pt, i) => (predictTree(full, [pt.x, pt.y]) === y[i] ? 1 : 0)))
    rec.f(() => ({ line: 2, note: `Tree finished. Training accuracy ${fmt(acc * 100, 1)}%. Deeper trees fit the training data harder and can overfit.`, panels: draw(full, 'r') }))
    return { headline: `${order.filter(o => !o.left).length} leaves, training accuracy ${fmt(acc * 100, 1)}%`, metrics: { leaves: order.filter(o => !o.left).length, accuracy: `${fmt(acc * 100, 1)}%` }, columns: ['node', 'n', 'split', 'impurity', 'gain'] }
  },
  complexity: { time: 'O(d · n log n · depth)', space: 'O(nodes)', note: 'Every level scans all candidate thresholds.', model: n => n * Math.log2(n), sizes: [200, 400, 800, 1600], gen: (n, s) => blobs(n, 3, s) },
}

// ============ Random forest classification ============
export const rforest: Algo = {
  id: 'rforest',
  name: 'Random forest classifier',
  topics: ['M044', 'M049'],
  data: 'labeled',
  params: [
    { key: 'trees', label: 'n_estimators', type: 'range', min: 1, max: 40, step: 1, default: 15 },
    { key: 'depth', label: 'max_depth', type: 'range', min: 1, max: 8, step: 1, default: 5 },
    { key: 'maxf', label: 'max_features', type: 'select', default: '1', options: [{ value: '1', label: '1 (random forest)' }, { value: '2', label: '2 (plain bagging)' }] },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 5 },
  ],
  presets: [{ id: 'moons', name: 'Moons', make: s => moons(70, s, 0.2) }, { id: 'xor', name: 'XOR', make: s => xor(70, s) }],
  code: [
    'for b in range(n_estimators):',
    '    idx = bootstrap sample of rows',
    '    tree = DecisionTree(max_depth, max_features)   # random feature subset per split',
    '    tree.fit(X[idx], y[idx])',
    'predict(x) = majority vote of all trees',
  ],
  run(pts: Pt[], p, rec) {
    const g = rng(+p.seed), e = extent(pts), X = toXY(pts), y = labels(pts), k = nClassesOf(pts), n = X.length
    const trees: TreeNode[] = []
    const vote = (x: number[], ts: TreeNode[]) => { const v = new Array(k).fill(0); ts.forEach(t => v[predictTree(t, x)]++); return argmax(v) }
    for (let b = 0; b < +p.trees; b++) {
      const idx = range(n).map(() => g.int(n))
      const t = buildTree(idx.map(i => X[i]), idx.map(i => y[i]), { maxDepth: +p.depth, minLeaf: 1, criterion: 'gini', nClasses: k, maxFeatures: +p.maxf, rng: g })
      trees.push(t)
      const inB = new Set(idx)
      const oobIdx = range(n).filter(i => !inB.has(i))
      const ts = trees.slice(), bb = b
      const acc = mean(X.map((x, i) => (vote(x, ts) === y[i] ? 1 : 0)))
      if (b < 8 || b % 4 === 0 || b === +p.trees - 1) rec.f(() => ({
        line: bb === 0 ? 2 : 4, note: `Tree ${bb + 1} trained on a bootstrap sample (${oobIdx.length} rows left out). Left: this tree alone. Right: the vote of all ${bb + 1} trees.`,
        vars: { b: bb + 1, 'ensemble acc': `${fmt(acc * 100, 1)}%` }, row: [bb + 1, oobIdx.length, `${fmt(acc * 100, 1)}%`],
        panels: [
          { kind: 'plane', title: `Tree ${bb + 1} alone`, x: e.x, y: e.y, region: { ...regionGrid(e.x, e.y, (a, c) => predictTree(t, [a, c]), 28, 20), o: 0.18 }, points: pts2scene(pts, (_, i) => ({ o: inB.has(i) ? 1 : 0.25 })) },
          { kind: 'plane', title: 'Forest vote', x: e.x, y: e.y, legend: classLegend(k), region: { ...regionGrid(e.x, e.y, (a, c) => vote([a, c], ts), 28, 20), o: 0.18 }, points: pts2scene(pts) },
        ],
      }))
    }
    const acc = mean(X.map((x, i) => (vote(x, trees) === y[i] ? 1 : 0)))
    return { headline: `${p.trees} trees, training accuracy ${fmt(acc * 100, 1)}%`, metrics: { accuracy: `${fmt(acc * 100, 1)}%` }, columns: ['tree', 'out-of-bag rows', 'ensemble accuracy'] }
  },
  complexity: { time: 'O(B · m · n log n · depth)', space: 'O(B · nodes)', note: 'm = features tried per split; independent trees run in parallel.', model: n => n * Math.log2(n), sizes: [200, 400, 800, 1600], gen: (n, s) => moons(n, s) },
}

// ============ SVM via SMO ============
export const svm: Algo = {
  id: 'svm',
  name: 'Support vector machine (SMO)',
  topics: ['M045', 'M046'],
  data: 'labeled',
  params: [
    { key: 'kernel', label: 'Kernel', type: 'select', default: 'linear', options: [{ value: 'linear', label: 'Linear' }, { value: 'rbf', label: 'RBF (Gaussian)' }, { value: 'poly', label: 'Polynomial (degree 2)' }] },
    { key: 'C', label: 'C (soft margin)', type: 'range', min: 0.05, max: 20, step: 0.05, default: 1 },
    { key: 'gamma', label: 'gamma (RBF)', type: 'range', min: 0.05, max: 3, step: 0.05, default: 0.5 },
  ],
  presets: [{ id: 'sep', name: 'Separable blobs', make: s => blobs(30, 2, s, 0.8) }, { id: 'rings', name: 'Rings (try RBF)', make: s => rings(40, s) }, { id: 'moons', name: 'Moons', make: s => moons(40, s) }],
  code: [
    'alpha = zeros(n);  E = -y                    # E[i] = f(x_i) - y_i, without b',
    'while True:',
    '    i = argmin E over points whose alpha*y can go up',
    '    j = argmax E over points whose alpha*y can go down',
    '    if E[j] - E[i] < tol: break              # KKT conditions hold: optimal',
    '    step = (E[j] - E[i]) / (K_ii + K_jj - 2 K_ij), clipped to the box [0, C]',
    '    alpha_i += y_i * step;  alpha_j -= y_j * step;  update E',
    'b = -mean(E[i] for 0 < alpha_i < C)',
    'f(x) = sum(alpha_i * y_i * K(x_i, x)) + b    # support vectors: alpha_i > 0',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), bin = binaryLabels(pts), sc = autoScaler(toXY(pts))
    const X = toXY(pts).map(sc.apply), y = bin.y.map(v => (v ? 1 : -1)), n = X.length, C = +p.C, gm = +p.gamma
    const K = (a: number[], b: number[]) => (p.kernel === 'rbf' ? Math.exp(-gm * ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)) : p.kernel === 'poly' ? (a[0] * b[0] + a[1] * b[1] + 1) ** 2 : a[0] * b[0] + a[1] * b[1])
    const Km = X.map(a => X.map(b => K(a, b)))
    const al: number[] = new Array(n).fill(0), E = y.map(v => -v)
    let b = 0
    const isSV = (i: number) => al[i] > 1e-8 * C
    const f = (x: number[]) => { let s = b; for (let i = 0; i < n; i++) if (al[i] > 0) s += al[i] * y[i] * K(X[i], x); return s }
    const up = (i: number) => (y[i] > 0 ? al[i] < C : al[i] > 0), down = (i: number) => (y[i] > 0 ? al[i] > 0 : al[i] < C)
    const pair = () => {
      let i = -1, j = -1
      for (let t = 0; t < n; t++) { if (up(t) && (i < 0 || E[t] < E[i])) i = t; if (down(t) && (j < 0 || E[t] > E[j])) j = t }
      return { i, j, gap: i < 0 || j < 0 ? 0 : E[j] - E[i] }
    }
    const offset = () => { const free = range(n).filter(i => al[i] > 1e-8 * C && al[i] < C * (1 - 1e-8)); if (free.length) return -mean(free.map(i => E[i])); const { i, j } = pair(); return i < 0 || j < 0 ? 0 : -(E[i] + E[j]) / 2 }
    const count = () => range(n).filter(isSV).length
    const scene = (hi: number[] = []): PlanePanel => {
      b = offset()
      const grid = regionGrid(e.x, e.y, (a, c) => { const v = f(sc.apply([a, c])); return (v >= 0 ? 1 : 0) + (Math.abs(v) < 1 ? FAINT : 0) }, 40, 28)
      return { kind: 'plane', x: e.x, y: e.y, legend: [...classLegend(2), { tone: 'muted', label: 'paler shade: inside the margin' }], region: { ...grid, o: 0.24 }, points: pts.map((pt, i) => ({ x: pt.x, y: pt.y, c: y[i] > 0 ? 1 : 0, r: isSV(i) ? 6 : 4, ring: hi.includes(i) ? 'accent' : isSV(i) ? 'ink' : undefined })) }
    }
    rec.f(() => ({ line: 1, note: `All alphas start at zero. Kernel: ${p.kernel}. Ringed points will become support vectors.${bin.note}${sc.on ? SCALE_NOTE : ''}`, panels: [scene()] }))
    let it = 0, gap = Infinity
    const LIMIT = 20000
    while (it < LIMIT) {
      const s = pair()
      gap = s.gap
      if (gap < 1e-3) break
      const { i, j } = s, eta = Math.max(1e-12, Km[i][i] + Km[j][j] - 2 * Km[i][j])
      const room = Math.min(y[i] > 0 ? C - al[i] : al[i], y[j] > 0 ? al[j] : C - al[j]), t = Math.min(gap / eta, room)
      al[i] = Math.min(C, Math.max(0, al[i] + y[i] * t)); al[j] = Math.min(C, Math.max(0, al[j] - y[j] * t))
      for (let q = 0; q < n; q++) E[q] += t * (Km[i][q] - Km[j][q])
      it++
      if (it <= 30 || (it <= 300 && it % 10 === 0) || (it <= 3000 && it % 200 === 0) || it % 4000 === 0) {
        const sv = count(), ai = al[i], aj = al[j], k = it
        rec.f(() => { const panel = scene([i, j]); return { line: 7, note: `Update ${k}: points ${i} and ${j} break the optimality conditions the most (gap ${fmt(gap, 3)}). New alphas ${fmt(ai)} and ${fmt(aj)}. ${sv} support vector(s) so far.`, vars: { i, j, gap: fmt(gap, 3), [`alpha_${i}`]: fmt(ai), [`alpha_${j}`]: fmt(aj), b: fmt(b), SVs: sv }, row: [k, `${i}, ${j}`, fmt(gap, 3), fmt(ai), fmt(aj), sv], panels: [panel] } })
      }
    }
    b = offset()
    const sv = count(), acc = mean(X.map((x, i) => ((f(x) >= 0 ? 1 : -1) === y[i] ? 1 : 0)))
    rec.f(() => ({ line: 9, note: `${it < LIMIT ? `Optimal after ${it} updates (largest violation ${fmt(gap, 4)})` : `Stopped after ${it} updates`} with ${sv} support vectors. Only they define the boundary; deleting any other point changes nothing.`, vars: { b: fmt(b), SVs: sv, accuracy: `${fmt(acc * 100, 1)}%` }, panels: [scene()] }))
    return { headline: `${sv} support vectors, training accuracy ${fmt(acc * 100, 1)}%`, metrics: { 'support vectors': sv, accuracy: `${fmt(acc * 100, 1)}%`, b: fmt(b), updates: it }, columns: ['update', 'pair', 'gap', 'alpha_i', 'alpha_j', 'SVs'] }
  },
  complexity: { time: 'O(n²) to O(n³)', space: 'O(n²) kernel matrix', note: 'Kernel SVMs get slow past tens of thousands of rows.', model: n => n * n, sizes: [50, 100, 150, 200, 300], gen: (n, s) => blobs(n, 2, s, 1.6) },
}

// ============ Kernel trick: lifting ============
export const kernelLift: Algo = {
  id: 'kernelLift',
  name: 'Kernel trick: lift to separate',
  topics: ['M046', 'M021'],
  data: 'labeled',
  params: [{ key: 'map', label: 'Feature map', type: 'select', default: 'radius', options: [{ value: 'radius', label: 'z = x² + y²' }, { value: 'prod', label: 'z = x · y' }] }],
  presets: [{ id: 'rings', name: 'Rings', make: s => rings(50, s) }, { id: 'xor', name: 'XOR (use x·y)', make: s => xor(50, s) }],
  code: [
    'phi(x, y) = (x, y, z)                    # add a new feature',
    'model = LogisticRegression().fit(phi(X), y)',
    '# a flat plane in (x, y, z) is a curve back in (x, y)',
    '# kernels compute phi(a) · phi(b) without building phi',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), { y, note: classNote } = binaryLabels(pts)
    const z = (a: number, b: number) => (p.map === 'radius' ? a * a + b * b : a * b)
    const lin = logisticFit(toXY(pts), y)
    const accLin = mean(pts.map((pt, i) => ((logisticProba(lin, [pt.x, pt.y]) >= 0.5 ? 1 : 0) === y[i] ? 1 : 0)))
    rec.f(() => ({ line: 2, note: `In the original space, this is the best a straight line can do (linear model accuracy ${fmt(accLin * 100, 1)}%).${classNote}`, panels: [{ kind: 'plane', x: e.x, y: e.y, legend: classLegend(2), region: { ...regionGrid(e.x, e.y, (a, b) => (logisticProba(lin, [a, b]) >= 0.5 ? 1 : 0)), o: 0.15 }, points: pts2scene(pts, (_, i) => ({ c: y[i] })) }] }))
    const Z = pts.map(pt => z(pt.x, pt.y))
    const ze = extent(pts.map((pt, i) => ({ x: pt.x, y: Z[i] })))
    rec.f(() => ({ line: 1, note: `Plot x against the new feature z = ${p.map === 'radius' ? 'x² + y²' : 'x·y'}. Now a horizontal line separates the classes.`, panels: [{ kind: 'plane', title: 'Lifted view', x: ze.x, y: ze.y, xLabel: 'x', yLabel: 'z', points: pts.map((pt, i) => ({ x: pt.x, y: Z[i], c: y[i] })) }] }))
    const lifted = logisticFit(pts.map((pt, i) => [pt.x, pt.y, Z[i]]), y)
    const pr = (a: number, b: number) => logisticProba(lifted, [a, b, z(a, b)])
    const acc = mean(pts.map((pt, i) => ((pr(pt.x, pt.y) >= 0.5 ? 1 : 0) === y[i] ? 1 : 0)))
    rec.f(() => ({ line: 3, note: `A linear model on (x, y, z) reaches ${fmt(acc * 100, 1)}%. Mapped back, its boundary is a curve.`, row: ['linear on (x, y)', `${fmt(accLin * 100, 1)}%`], panels: [{ kind: 'plane', x: e.x, y: e.y, legend: classLegend(2), region: { ...regionGrid(e.x, e.y, (a, b) => (pr(a, b) >= 0.5 ? 1 : 0)), o: 0.18 }, points: pts2scene(pts, (_, i) => ({ c: y[i] })) }] }))
    rec.f(() => ({ line: 4, note: 'An RBF kernel does this with infinitely many features, computing only similarities between pairs of points.', row: ['linear on (x, y, z)', `${fmt(acc * 100, 1)}%`], panels: [] }))
    return { headline: `Accuracy ${fmt(accLin * 100, 1)}% → ${fmt(acc * 100, 1)}% after adding z`, metrics: { before: `${fmt(accLin * 100, 1)}%`, after: `${fmt(acc * 100, 1)}%` }, columns: ['model', 'accuracy'] }
  },
  complexity: { time: 'O(n · D) with D lifted features', space: 'O(n · D)', note: 'Explicit maps grow D; kernels avoid it at O(n²) memory.', model: n => n, sizes: [1000, 2000, 4000], gen: (n, s) => rings(n, s) },
}

// ============ Class imbalance ============
export const imbalance: Algo = {
  id: 'imbalance',
  name: 'Class imbalance: weights and SMOTE',
  topics: ['M047', 'M067'],
  data: 'labeled',
  params: [
    { key: 'fix', label: 'Fix', type: 'select', default: 'smote', options: [{ value: 'none', label: 'None' }, { value: 'weights', label: "class_weight='balanced'" }, { value: 'smote', label: 'SMOTE oversampling' }] },
    { key: 'ratio', label: 'Minority share', type: 'range', min: 0.05, max: 0.5, step: 0.05, default: 0.1 },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 8 },
  ],
  presets: [{ id: 'imb', name: 'Rare positives', make: s => twoClassOverlap(150, s, 1.4, 0.5) }],
  code: [
    'model = LogisticRegression().fit(X, y)         # baseline',
    'if fix == "weights": weight_c = n / (k * count_c)',
    'if fix == "smote":',
    '    for each minority point a: pick neighbour b of the same class',
    '        new = a + rand() * (b - a)               # synthetic point',
    'refit and compare recall on the minority class',
  ],
  run(pts0: Pt[], p, rec) {
    const g = rng(+p.seed)
    // the rarest class is the minority; keep only as many of its points as the chosen share allows, never invent any
    const raw = labels(pts0), count = (c: number) => raw.filter(v => v === c).length
    const rare = Array.from(new Set(raw)).sort((a, b) => count(a) - count(b) || b - a)[0]
    const pos = pts0.filter((_, i) => raw[i] === rare), neg = pts0.filter((_, i) => raw[i] !== rare)
    const want = Math.min(pos.length, Math.max(3, Math.round(neg.length * (+p.ratio / (1 - +p.ratio)))))
    const pts = [...neg.map(t => ({ ...t, label: 0 })), ...pos.slice(0, want).map(t => ({ ...t, label: 1 }))]
    const e = extent(pts), y = labels(pts)
    const recall = (w: number[], P: Pt[]) => { const ps = P.filter(t => t.label === 1); return ps.length ? mean(ps.map(t => (logisticProba(w, [t.x, t.y]) >= 0.5 ? 1 : 0))) : 0 }
    const accOf = (w: number[]) => mean(pts.map(t => ((logisticProba(w, [t.x, t.y]) >= 0.5 ? 1 : 0) === t.label ? 1 : 0)))
    const show = (w: number[], P: Pt[], extra: Pt[] = []): PlanePanel => ({ kind: 'plane', x: e.x, y: e.y, legend: [...classLegend(2, ['majority', 'minority']), ...(extra.length ? [{ tone: 'accent' as const, label: 'synthetic' }] : [])], region: { ...regionGrid(e.x, e.y, (a, b) => (logisticProba(w, [a, b]) >= 0.5 ? 1 : 0)), o: 0.15 }, points: [...pts2scene(P), ...extra.map(t => ({ x: t.x, y: t.y, c: 1, ring: 'accent' as const, r: 4 }))] })
    const base = logisticFit(toXY(pts), y)
    const n1 = y.filter(v => v === 1).length
    rec.f(() => ({ line: 1, note: `Class ${rare} is the minority: ${n1} of ${pts.length} points${want < pos.length ? ` (${pos.length - want} more were set aside to reach the chosen share)` : ''}. The baseline gets ${fmt(accOf(base) * 100, 1)}% accuracy but recalls only ${fmt(recall(base, pts) * 100, 1)}% of positives.`, vars: { positives: n1, accuracy: `${fmt(accOf(base) * 100, 1)}%`, recall: `${fmt(recall(base, pts) * 100, 1)}%` }, row: ['baseline', `${fmt(accOf(base) * 100, 1)}%`, `${fmt(recall(base, pts) * 100, 1)}%`], panels: [show(base, pts)] }))
    let fixed = base
    if (p.fix === 'weights') {
      const w = y.map(v => pts.length / (2 * (v === 1 ? n1 : pts.length - n1)))
      fixed = logisticFit(toXY(pts), y, { weights: w })
      rec.f(() => ({ line: 2, note: `Each positive now counts ${fmt(w[y.indexOf(1)], 2)}× in the loss, so missing one costs more.`, vars: { 'weight(pos)': fmt(w[y.indexOf(1)], 2), 'weight(neg)': fmt(w[y.indexOf(0)], 2) }, panels: [show(fixed, pts)] }))
    } else if (p.fix === 'smote') {
      const P = pts.filter(t => t.label === 1), syn: Pt[] = []
      const need = pts.length - 2 * P.length
      for (let s = 0; s < need; s++) {
        const a = P[s % P.length]
        const nb = P.filter(t => t !== a).sort((u, v) => dist2(u.x, u.y, a.x, a.y) - dist2(v.x, v.y, a.x, a.y)).slice(0, 5)
        const b = nb[g.int(nb.length)] ?? a, t = g.next()
        syn.push({ x: r(a.x + t * (b.x - a.x), 2), y: r(a.y + t * (b.y - a.y), 2), label: 1 })
        const snap = syn.slice()
        if (s < 10) rec.f(() => ({ line: 5, note: `New synthetic point on the segment between two real positives (t = ${fmt(t, 2)}).`, vars: { made: snap.length, t: fmt(t, 2) }, panels: [{ ...show(base, pts, snap), lines: [{ x1: a.x, y1: a.y, x2: b.x, y2: b.y, tone: 'accent', dash: true }] }] }))
      }
      const all = [...pts, ...syn]
      fixed = logisticFit(toXY(all), labels(all))
      rec.f(() => ({ line: 5, note: `${syn.length} synthetic positives balance the classes.`, panels: [show(fixed, pts, syn)] }))
    }
    rec.f(() => ({ line: 6, note: `After the fix: accuracy ${fmt(accOf(fixed) * 100, 1)}%, minority recall ${fmt(recall(fixed, pts) * 100, 1)}%. Accuracy alone hid the problem.`, row: [String(p.fix), `${fmt(accOf(fixed) * 100, 1)}%`, `${fmt(recall(fixed, pts) * 100, 1)}%`], panels: [show(fixed, pts)] }))
    return { headline: `Recall ${fmt(recall(base, pts) * 100, 1)}% → ${fmt(recall(fixed, pts) * 100, 1)}%`, metrics: { 'baseline recall': `${fmt(recall(base, pts) * 100, 1)}%`, 'fixed recall': `${fmt(recall(fixed, pts) * 100, 1)}%` }, columns: ['model', 'accuracy', 'minority recall'] }
  },
  complexity: { time: 'O(m²) neighbour search for SMOTE + O(epochs · n) fit', space: 'O(n)', note: 'm = minority count.', model: n => n, sizes: [400, 800, 1600], gen: (n, s) => twoClassOverlap(n, s, 1.4, 0.1) },
}

// ============ Calibration ============
export const calibration: Algo = {
  id: 'calibration',
  name: 'Probability calibration (Platt)',
  topics: ['M048', 'M084'],
  data: 'none',
  params: [{ key: 'bins', label: 'Bins', type: 'range', min: 4, max: 12, step: 1, default: 8 }, { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 6 }],
  presets: [{ id: 'over', name: 'An over-confident model', make: () => null }],
  code: [
    'p = model.predict_proba(X_val)[:, 1]',
    'for each bin of p: compare mean(p) with mean(y)   # reliability',
    'fit sigmoid(a * logit(p) + b) to y                # Platt scaling',
    'p_cal = sigmoid(a * logit(p) + b)',
  ],
  run(_d, p, rec) {
    const g = rng(+p.seed), B = +p.bins
    const half = 300 // Platt is fitted on the first half and every score below comes from the second half
    const true_p = range(2 * half).map(() => g.next())
    const y = true_p.map(t => (g.next() < t ? 1 : 0))
    const logit = (v: number) => Math.log(Math.max(1e-6, v) / Math.max(1e-6, 1 - v))
    const raw = true_p.map(t => sigmoid(3 * logit(t))) // over-confident scores
    const test = range(half).map(i => half + i)
    const rel = (s: number[]) => range(B).map(b => { const ids = test.filter(i => s[i] >= b / B && (s[i] < (b + 1) / B || b === B - 1)); return ids.length ? [mean(ids.map(i => s[i])), mean(ids.map(i => y[i]))] as XY : null }).filter(Boolean) as XY[]
    const brier = (s: number[]) => mean(test.map(i => (s[i] - y[i]) ** 2))
    const diag = { pts: [[0, 0], [1, 1]] as XY[], tone: 'muted' as const, dash: true, w: 1.5 }
    const R1 = rel(raw)
    rec.f(() => ({ line: 2, note: `Reliability diagram: points below the diagonal mean the model says "90%" when it is right less often. Brier score ${fmt(brier(raw))}.`, vars: { brier: fmt(brier(raw)) }, row: ['raw', fmt(brier(raw))], panels: [{ kind: 'plane', title: 'Reliability', x: [0, 1], y: [0, 1], xLabel: 'predicted probability', yLabel: 'observed frequency', paths: [diag, { pts: R1, tone: 'c1', w: 2 }], points: R1.map(([a, b]) => ({ x: a, y: b, c: 1 })) }] }))
    const Z = raw.map(logit)
    const w = logisticFit(Z.slice(0, half).map(z => [z]), y.slice(0, half), { C: 1e6 })
    const cal = Z.map(z => sigmoid(w[0] + w[1] * z))
    const R2 = rel(cal)
    rec.f(() => ({ line: 3, note: `Fitted on ${half} held-out rows, Platt scaling learned a = ${fmt(w[1])}, b = ${fmt(w[0])}. An a below 1 softens over-confident scores.`, vars: { a: fmt(w[1]), b: fmt(w[0]) }, panels: [{ kind: 'plane', title: 'Mapping raw → calibrated', x: [0, 1], y: [0, 1], xLabel: 'raw p', yLabel: 'calibrated p', paths: [diag, { pts: range(51).map(i => { const v = Math.min(0.999, Math.max(0.001, i / 50)); return [v, sigmoid(w[0] + w[1] * logit(v))] as XY }), tone: 'accent', w: 2 }] }] }))
    rec.f(() => ({ line: 4, note: `On ${half} fresh rows the calibrated curve hugs the diagonal. Brier score ${fmt(brier(raw))} → ${fmt(brier(cal))}.`, row: ['Platt', fmt(brier(cal))], panels: [{ kind: 'plane', title: 'Reliability after calibration', x: [0, 1], y: [0, 1], xLabel: 'predicted probability', yLabel: 'observed frequency', legend: [{ tone: 'c1', label: 'raw' }, { tone: 'c0', label: 'calibrated' }], paths: [diag, { pts: R1, tone: 'c1', w: 1.5, dash: true }, { pts: R2, tone: 'c0', w: 2.5 }], points: R2.map(([a, b]) => ({ x: a, y: b, c: 0 })) }] }))
    return { headline: `Brier ${fmt(brier(raw))} → ${fmt(brier(cal))}`, metrics: { 'Brier raw': fmt(brier(raw)), 'Brier calibrated': fmt(brier(cal)) }, columns: ['scores', 'Brier'] }
  },
  complexity: { time: 'O(n) binning + O(epochs · n) Platt fit', space: 'O(n)', note: 'Needs a held-out set the model did not train on.', model: n => n, sizes: [], gen: () => null },
}
