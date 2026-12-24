import { blobs, missingTable, moons, series, twoClassOverlap, values1d } from '../datasets'
import { argmax, dist2, extent, lstsq, mean, median, quantile, r, range, rng, sampleStd, std } from '../math'
import { labels, logisticClassifier, logisticFit, logisticProba, nClassesOf } from '../models'
import { classLegend, fmt, pts2scene } from '../scene'
import type { Algo, PlanePanel, Pt, TableData, XY } from '../types'

// ============ AI ⊃ ML ⊃ DL ============
export const venn: Algo = {
  id: 'venn',
  name: 'AI, ML and DL as nested sets',
  topics: ['M001'],
  data: 'none',
  params: [],
  presets: [{ id: 'v', name: 'Concept map', make: () => null }],
  code: [
    'AI = any technique that makes machines act intelligently',
    'ML = AI that learns rules from data instead of being hand-coded',
    'DL = ML with many-layered neural networks',
    'assert DL ⊂ ML ⊂ AI',
  ],
  run(_d, _p, rec) {
    const circ = (rr: number, tone: 'c0' | 'c1' | 'c2', y0: number) => ({ cx: 0, cy: y0, r: rr, tone, fill: true, o: 0.18 })
    const base = (k: number): PlanePanel => ({
      kind: 'plane', bare: 'both', x: [-5, 5], y: [-4.2, 4.2],
      circles: [circ(4, 'c0', 0), circ(2.7, 'c1', -1.1), circ(1.4, 'c2', -2.1)].slice(0, k),
      texts: [
        { x: 0, y: 3.2, text: 'AI: search, rules, planning, chess engines', anchor: 'middle' as const },
        { x: 0, y: 0.55, text: 'ML: regression, trees, SVM, k-means', anchor: 'middle' as const },
        { x: 0, y: -2.2, text: 'DL: CNNs, transformers', anchor: 'middle' as const },
      ].slice(0, k),
    })
    rec.f(() => ({ line: 1, note: 'AI is the broadest idea. A hand-written chess engine is AI without any learning.', panels: [base(1)] }))
    rec.f(() => ({ line: 2, note: 'ML is the part of AI where the rules come from data. Most of your 85 topics live here.', panels: [base(2)] }))
    rec.f(() => ({ line: 3, note: 'Deep learning is the part of ML that stacks many neural-network layers and learns its own features.', panels: [base(3)] }))
    rec.f(() => ({ line: 4, note: 'Every DL model is ML, and every ML model is AI. The reverse is not true.', panels: [base(3)] }))
    return { headline: 'DL ⊂ ML ⊂ AI' }
  },
  complexity: { time: 'concept only', space: 'concept only', note: 'Nothing to compute here.', model: n => n, sizes: [], gen: () => null },
}

// ============ Label propagation (semi-supervised) ============
export const labelprop: Algo = {
  id: 'labelprop',
  name: 'Label spreading (semi-supervised)',
  topics: ['M005', 'M002', 'M004'],
  data: 'labeled',
  params: [
    { key: 'known', label: 'Labelled points per class', type: 'range', min: 1, max: 6, step: 1, default: 2 },
    { key: 'k', label: 'Neighbours in graph', type: 'range', min: 3, max: 10, step: 1, default: 6 },
    { key: 'alpha', label: 'alpha (trust in neighbours)', type: 'range', min: 0.1, max: 0.99, step: 0.01, default: 0.9 },
    { key: 'iters', label: 'Iterations', type: 'range', min: 1, max: 60, step: 1, default: 25 },
  ],
  presets: [{ id: 'moons', name: 'Moons, labels hidden', make: s => moons(70, s, 0.08) }, { id: 'blobs', name: 'Three blobs', make: s => blobs(60, 3, s, 0.7) }],
  code: [
    'y[unlabelled] = -1                      # most labels are unknown',
    'W = kNN graph (0/1, symmetric);  S = D^-1/2 @ W @ D^-1/2',
    'F = one-hot(y) for labelled rows, 0 otherwise',
    'for it in range(iters):',
    '    F = alpha * S @ F + (1 - alpha) * Y0   # neighbours share beliefs',
    'labels = argmax(F, axis=1)',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), y = labels(pts), k = Math.max(...y) + 1, n = pts.length
    const known = new Set<number>()
    for (let c = 0; c < k; c++) range(n).filter(i => y[i] === c).slice(0, +p.known).forEach(i => known.add(i))
    const nb = range(n).map(i => range(n).filter(j => j !== i).sort((a, b) => dist2(pts[i].x, pts[i].y, pts[a].x, pts[a].y) - dist2(pts[i].x, pts[i].y, pts[b].x, pts[b].y)).slice(0, +p.k))
    // symmetric 0/1 graph, normalised by both degrees as in LabelSpreading
    const link = range(n).map(() => new Set<number>())
    nb.forEach((js, i) => js.forEach(j => { link[i].add(j); link[j].add(i) }))
    const al = +p.alpha, deg = link.map(s => Math.sqrt(s.size)), S = link.map((s, i) => Array.from(s, j => [j, 1 / (deg[i] * deg[j])] as const))
    const Y0: number[][] = range(n).map(i => range(k).map(c => (known.has(i) && y[i] === c ? 1 : 0)))
    let F = Y0.map(row => row.slice())
    const guess = () => F.map(row => (row.every(v => v < 1e-12) ? -1 : argmax(row)))
    const scene = (): PlanePanel => { const gg = guess(); return { kind: 'plane', x: e.x, y: e.y, legend: classLegend(k), lines: range(n).flatMap(i => nb[i].slice(0, 2).map(j => ({ x1: pts[i].x, y1: pts[i].y, x2: pts[j].x, y2: pts[j].y, tone: 'muted' as const, w: 0.6, o: 0.5 }))), points: pts.map((q, i) => ({ x: q.x, y: q.y, c: gg[i], r: known.has(i) ? 7 : 4, ring: known.has(i) ? 'ink' : undefined, o: gg[i] < 0 ? 0.35 : 1 })) } }
    rec.f(() => ({ line: 1, note: `Only ${known.size} of ${n} points keep their label (ringed). Grey points are unlabelled.`, panels: [scene()] }))
    for (let it = 0; it < +p.iters; it++) {
      F = range(n).map(i => range(k).map(c => al * S[i].reduce((a, [j, w]) => a + w * F[j][c], 0) + (1 - al) * Y0[i][c]))
      const gg = guess(), acc = mean(range(n).map(i => (gg[i] === y[i] ? 1 : 0))), done = gg.filter(v => v >= 0).length, itt = it
      rec.f(() => ({ line: 5, note: `Iteration ${itt + 1}: beliefs flow along the graph. ${done} points now have a guess; ${fmt(acc * 100, 1)}% match the hidden truth.`, vars: { it: itt + 1, guessed: done }, row: [itt + 1, done, `${fmt(acc * 100, 1)}%`], panels: [scene()] }))
    }
    const gg = guess(), acc = mean(range(n).map(i => (gg[i] === y[i] ? 1 : 0)))
    return { headline: `${known.size} labels spread to ${n} points, ${fmt(acc * 100, 1)}% correct`, metrics: { accuracy: `${fmt(acc * 100, 1)}%` }, columns: ['iteration', 'points with a guess', 'match truth'] }
  },
  complexity: { time: 'O(n² ) graph + O(iters · n · k)', space: 'O(n · k)', note: 'Building the neighbour graph dominates.', model: n => n * n, sizes: [100, 200, 400, 800], gen: (n, s) => moons(n, s, 0.08) },
}

// ============ Self-supervised: masked prediction ============
export const masked: Algo = {
  id: 'masked',
  name: 'Self-supervised: predict the masked value',
  topics: ['M006'],
  data: 'none',
  params: [{ key: 'mask', label: 'Mask rate', type: 'range', min: 0.1, max: 0.5, step: 0.05, default: 0.2 }, { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 3 }],
  presets: [{ id: 's', name: 'Seasonal signal (no labels)', make: () => null }],
  code: [
    'x = unlabelled sequence',
    'mask random positions; target = original values there   # labels made from data',
    'model learns to predict x[t] from x[t-2], x[t-1], x[t+1], x[t+2]',
    'learned weights = features reusable for later tasks',
  ],
  run(_d, p, rec) {
    const s = series(60, +p.seed, 12, 0.05, 0.3), g = rng(+p.seed + 1)
    const ids = range(s.length - 4).map(i => i + 2)
    const maskIds = new Set(g.shuffle(ids).slice(0, Math.round(ids.length * +p.mask)))
    const yr = extent(s.map((v, i) => ({ x: i, y: v }))).y
    const scene = (pred?: Map<number, number>): PlanePanel => ({ kind: 'plane', x: [0, s.length - 1], y: yr, xLabel: 't', yLabel: 'x', paths: [{ pts: s.map((v, i) => [i, v] as XY), tone: 'muted', w: 1 }], points: [...s.map((v, i) => ({ x: i, y: v, c: -1, tone: maskIds.has(i) ? 'muted' as const : 'c0' as const, o: maskIds.has(i) ? 0.3 : 1, r: 3 })), ...(pred ? Array.from(pred.entries()).map(([i, v]) => ({ x: i, y: v, c: -1, tone: 'accent' as const, r: 5 })) : [])] })
    rec.f(() => ({ line: 2, note: `No labels exist, so we create them: ${maskIds.size} values are hidden (faded) and become prediction targets.`, panels: [scene()] }))
    const train = ids.filter(i => !maskIds.has(i))
    const row = (i: number) => [1, s[i - 2], s[i - 1], s[i + 1], s[i + 2]]
    const w = lstsq(train.map(row), train.map(i => s[i]), 0.1)
    const pred = new Map(Array.from(maskIds).map(i => [i, w.reduce((a, c, j) => a + c * row(i)[j], 0)]))
    const err = Math.sqrt(mean(Array.from(maskIds).map(i => ((pred.get(i) as number) - s[i]) ** 2)))
    rec.f(() => ({ line: 3, note: `A model learned from the context around visible values. Predictions for the masked ones are in gold (RMSE ${fmt(err)}).`, vars: { RMSE: fmt(err) }, panels: [scene(pred)] }))
    rec.f(() => ({ line: 4, note: 'Language models do the same with masked or next tokens, at enormous scale.', panels: [{ kind: 'bars', title: 'Learned context weights', items: ['bias', 'x[t-2]', 'x[t-1]', 'x[t+1]', 'x[t+2]'].map((l, j) => ({ label: l, value: w[j], tone: j ? 'c0' : 'muted' })) }] }))
    return { headline: `Masked values recovered with RMSE ${fmt(err)}`, metrics: { RMSE: fmt(err) } }
  },
  complexity: { time: 'O(n · w²)', space: 'O(n · w)', note: 'w = context window.', model: n => n, sizes: [], gen: () => null },
}

// ============ Train / validation / test split ============
export const split: Algo = {
  id: 'split',
  name: 'Train / validation / test split',
  topics: ['M011', 'M070'],
  data: 'labeled',
  params: [
    { key: 'val', label: 'Validation share', type: 'range', min: 0, max: 0.4, step: 0.05, default: 0.2 },
    { key: 'test', label: 'Test share', type: 'range', min: 0.1, max: 0.4, step: 0.05, default: 0.2 },
    { key: 'stratify', label: 'Stratify by class', type: 'select', default: 'yes', options: [{ value: 'yes', label: 'Yes (stratify=y)' }, { value: 'no', label: 'No' }, { value: 'both', label: 'Compare both' }] },
    { key: 'seed', label: 'random_state', type: 'range', min: 1, max: 99, step: 1, default: 42 },
  ],
  presets: [{ id: 'imb', name: 'Imbalanced classes', make: s => twoClassOverlap(50, s, 1.5, 0.25) }, { id: 'b3', name: 'Three classes', make: s => blobs(45, 3, s) }],
  code: [
    'idx = shuffle(range(n), random_state)',
    'if stratify: shuffle and cut each class separately',
    'test  = idx[:n_test]',
    'val   = idx[n_test : n_test + n_val]',
    'train = idx[n_test + n_val:]           # never peek at test until the end',
  ],
  run(pts: Pt[], p, rec) {
    const g = rng(+p.seed), n = pts.length, y = labels(pts), k = Math.max(...y) + 1, e = extent(pts)
    const cut = (stratify: boolean) => {
      const out: string[] = new Array(n).fill('train')
      for (const grp of stratify ? range(k).map(c => range(n).filter(i => y[i] === c)) : [range(n)]) {
        const sh = g.shuffle(grp), nt = Math.ceil(sh.length * +p.test - 1e-9), nv = Math.min(sh.length - nt, Math.ceil(sh.length * +p.val - 1e-9))
        sh.forEach((i, j) => (out[i] = j < nt ? 'test' : j < nt + nv ? 'val' : 'train'))
      }
      return out
    }
    let role = cut(p.stratify === 'yes')
    const tone = (rl: string) => (rl === 'train' ? 'c0' : rl === 'val' ? 'c2' : 'c1') as 'c0' | 'c1' | 'c2'
    const show = (upto: string[]): PlanePanel => ({ kind: 'plane', x: e.x, y: e.y, legend: [{ tone: 'c0', label: 'train' }, { tone: 'c2', label: 'validation' }, { tone: 'c1', label: 'test' }], points: pts.map((q, i) => ({ x: q.x, y: q.y, c: y[i], tone: upto.includes(role[i]) ? tone(role[i]) : 'muted', r: 4.8, o: upto.includes(role[i]) ? 1 : 0.4 })) })
    const share = (rl: string) => range(k).map(c => { const m = range(n).filter(i => role[i] === rl); return m.length ? m.filter(i => y[i] === c).length / m.length : 0 })
    const bars = () => ({ kind: 'bars' as const, title: `Share of class ${k - 1} in each split`, domain: [0, 1] as XY, items: ['train', 'val', 'test'].map(rl => ({ label: rl, value: share(rl)[k - 1] ?? 0, tone: tone(rl) })) })
    rec.f(() => ({ line: 1, note: `${n} samples (X has shape (${n}, 2)), the shape shows the class.`, vars: { 'X.shape': `(${n}, 2)`, 'y.shape': `(${n},)` }, panels: [show([])] }))
    if (p.stratify === 'both') {
      // the same rows cut twice: once at random, once class by class
      const all = mean(y.map(v => (v === k - 1 ? 1 : 0))), pc = (v: number) => `${fmt(100 * v, 1)}%`, parts = ['train', 'val', 'test'].filter(rl => role.includes(rl)), gaps: number[] = []
      rec.f(() => ({ line: 1, note: `Class ${k - 1} makes up ${pc(all)} of the data. A fair split keeps that share in every part.`, vars: { [`share of class ${k - 1}`]: pc(all) }, panels: [show([])] }))
      const both: { label: string; value: number; tone: 'muted' | 'good' }[] = []
      for (const st of [false, true]) {
        if (st) role = cut(true)
        const sh = parts.map(rl => share(rl)[k - 1]), gap = Math.max(...sh) - Math.min(...sh), pic = [show(parts), bars()], size = parts.map(rl => role.filter(v => v === rl).length)
        gaps.push(gap)
        parts.forEach((rl, i) => both.push({ label: `${st ? 'strat.' : 'random'} ${rl}`, value: sh[i], tone: st ? 'good' : 'muted' }))
        rec.f(() => ({ line: st ? 2 : 1, note: `${st ? 'Stratified: each class is cut separately' : 'Random cut: luck decides'}. Class ${k - 1} is ${parts.map((rl, i) => `${pc(sh[i])} of ${rl}`).join(', ')}.`, vars: { stratify: st ? 'y' : 'None', 'largest gap': pc(gap) }, panels: pic }))
        parts.forEach((rl, i) => rec.f(() => ({ line: st ? 2 : 1, note: `${st ? 'Stratified' : 'Random'} ${rl}: ${size[i]} rows, ${pc(sh[i])} in class ${k - 1}. The whole data has ${pc(all)}.`, row: [`${st ? 'stratified' : 'random'} ${rl}`, size[i], pc(sh[i])], panels: [] })))
      }
      rec.f(() => ({ line: 2, note: `Side by side: the random parts differ by up to ${pc(gaps[0])}, the stratified ones by ${pc(gaps[1])}. With few rows of a class, that difference is large.`, vars: { 'gap at random': pc(gaps[0]), 'gap stratified': pc(gaps[1]) }, panels: [show(parts), { kind: 'bars', title: `Share of class ${k - 1}`, items: both }] }))
      return { headline: `Largest gap between the parts: ${pc(gaps[0])} at random, ${pc(gaps[1])} stratified`, metrics: { 'gap at random': pc(gaps[0]), 'gap stratified': pc(gaps[1]) }, columns: ['part', 'rows', `share of class ${k - 1}`] }
    }
    rec.f(() => ({ line: 3, note: `${role.filter(v => v === 'test').length} rows locked away as the test set.`, panels: [show(['test'])] }))
    if (+p.val > 0) rec.f(() => ({ line: 4, note: `${role.filter(v => v === 'val').length} rows for validation: tune hyperparameters here.`, panels: [show(['test', 'val'])] }))
    rec.f(() => ({ line: 5, note: `${p.stratify === 'yes' ? 'Stratified: every split keeps the same class mix.' : 'Not stratified: class shares can drift between splits.'}`, panels: [show(['test', 'val', 'train']), bars()] }))
    ;['train', 'val', 'test'].forEach(rl => { const m = range(n).filter(i => role[i] === rl); rec.f(() => ({ line: 5, note: `${rl}: ${m.length} rows, class shares ${share(rl).map(v => fmt(v, 2)).join(' / ')}.`, row: [rl, m.length, share(rl).map(v => fmt(v, 2)).join(' / ')], panels: [] })) })
    return { headline: `train ${role.filter(v => v === 'train').length} · val ${role.filter(v => v === 'val').length} · test ${role.filter(v => v === 'test').length}`, columns: ['split', 'rows', 'class shares'] }
  },
  complexity: { time: 'O(n)', space: 'O(n)', note: 'A shuffle and three slices.', model: n => n, sizes: [10000, 20000, 40000, 80000], gen: (n, s) => twoClassOverlap(n, s) },
}

// ============ Cross-validation schemes ============
export const kfold: Algo = {
  id: 'kfold',
  name: 'K-fold, stratified and time-series CV',
  topics: ['M024', 'M070', 'M071'],
  data: 'labeled',
  params: [
    { key: 'k', label: 'Folds', type: 'range', min: 2, max: 8, step: 1, default: 5 },
    { key: 'scheme', label: 'Scheme', type: 'select', default: 'kfold', options: [{ value: 'kfold', label: 'KFold (shuffled)' }, { value: 'strat', label: 'StratifiedKFold' }, { value: 'time', label: 'TimeSeriesSplit' }] },
  ],
  presets: [{ id: 'o', name: '30 samples, imbalanced', make: s => twoClassOverlap(30, s, 1.6, 0.3) }],
  code: [
    'scores = []',
    'for fold, (tr, va) in enumerate(cv.split(X, y)):',
    '    model = LogisticRegression().fit(X[tr], y[tr])',
    '    scores.append(model.score(X[va], y[va]))',
    'print(mean(scores), std(scores))',
  ],
  run(pts: Pt[], p, rec) {
    const n = pts.length, k = Math.min(+p.k, n - 1), y = labels(pts), nc = nClassesOf(pts), g = rng(42)
    let folds: { tr: number[]; va: number[] }[] = []
    if (p.scheme === 'time') {
      const size = Math.max(1, Math.floor(n / (k + 1))), first = n - k * size // like TimeSeriesSplit: the folds end at the last sample
      folds = range(k).map(f => ({ tr: range(first + f * size), va: range(size).map(i => first + f * size + i) }))
    } else {
      const order = p.scheme === 'strat' ? range(nc).flatMap(c => g.shuffle(range(n).filter(i => y[i] === c))) : g.shuffle(range(n))
      const fid = new Array(n).fill(0)
      order.forEach((i, j) => (fid[i] = j % k))
      folds = range(k).map(f => ({ va: range(n).filter(i => fid[i] === f), tr: range(n).filter(i => fid[i] !== f) }))
    }
    const scores: number[] = []
    const grid = (upto: number) => ({ kind: 'heat' as const, title: 'Rows = folds, columns = samples (in time order)', legend: [{ tone: 'c0' as const, label: 'train' }, { tone: 'c1' as const, label: 'validation' }], rows: folds.map((_, f) => `fold ${f + 1}`), cols: range(n).map(i => (i % 5 === 0 ? String(i) : '')), scale: 'class' as const, values: folds.map((fd, f) => range(n).map(i => (f > upto ? null : fd.va.includes(i) ? 1 : fd.tr.includes(i) ? 0 : null))), texts: folds.map((_, f) => range(n).map(i => (f <= upto ? String(y[i]) : null))) })
    folds.forEach((fd, f) => {
      const predict = logisticClassifier(fd.tr.map(i => [pts[i].x, pts[i].y]), fd.tr.map(i => y[i]), nc)
      const sc = mean(fd.va.map(i => (predict([pts[i].x, pts[i].y]) === y[i] ? 1 : 0)))
      scores.push(sc)
      const share = range(nc).map(c => fmt(100 * mean(fd.va.map(i => (y[i] === c ? 1 : 0))), 0))
      const mix = nc <= 2 ? `${share[1] ?? 0}%` : `${share.join(' / ')}%`
      rec.f(() => ({ line: 4, note: `Fold ${f + 1}: train on ${fd.tr.length} rows (cyan), validate on ${fd.va.length} (pink). Accuracy ${fmt(sc * 100, 1)}%, ${nc <= 2 ? 'positives in validation' : 'class mix in validation'} ${mix}.`, vars: { fold: f + 1, train: fd.tr.length, val: fd.va.length, score: fmt(sc, 3) }, row: [f + 1, fd.tr.length, fd.va.length, mix, fmt(sc, 3)], panels: [grid(f)] }))
    })
    rec.f(() => ({ line: 5, note: `CV accuracy ${fmt(mean(scores), 3)} ± ${fmt(std(scores), 3)}. ${p.scheme === 'time' ? 'Time order is respected: you never train on the future.' : p.scheme === 'strat' ? 'Each fold keeps the class balance.' : 'Plain KFold can give folds with very different class balance.'}`, panels: [grid(k), { kind: 'bars', title: 'Score per fold', domain: [0, 1], items: scores.map((s, f) => ({ label: `fold ${f + 1}`, value: s, tone: 'c0' })) }] }))
    return { headline: `${p.scheme} CV: ${fmt(mean(scores), 3)} ± ${fmt(std(scores), 3)}`, metrics: { mean: fmt(mean(scores), 3), std: fmt(std(scores), 3) }, columns: ['fold', 'train rows', 'val rows', nc <= 2 ? 'val positives' : 'val class mix', 'accuracy'] }
  },
  complexity: { time: 'O(k · cost(fit))', space: 'O(n)', note: 'You pay for k separate trainings.', model: n => n, sizes: [1000, 2000, 4000], gen: (n, s) => twoClassOverlap(n, s) },
}

// ============ EDA ============
export const eda: Algo = {
  id: 'eda',
  name: 'Exploratory data analysis',
  topics: ['M015', 'M016'],
  data: 'table',
  params: [{ key: 'bins', label: 'Histogram bins', type: 'range', min: 3, max: 12, step: 1, default: 6 }],
  presets: [{ id: 'people', name: 'Small survey table', make: s => missingTable(s, 14) }],
  code: [
    "df = pd.read_csv('data.csv')",
    'df.info()                     # types and missing counts',
    'df.describe()                 # mean, std, quartiles',
    'df.isna().mean()              # share missing per column',
    'df.hist(bins=30)              # shape of each column',
  ],
  run(t: TableData, p, rec) {
    const cols = t.columns
    const colVals = (j: number) => t.rows.map(row => row[j]).filter((v): v is number => v !== null)
    rec.f(() => ({ line: 1, note: `Loaded ${t.rows.length} rows × ${cols.length} columns. Empty cells are missing values.`, panels: [{ kind: 'table', title: 'df.head()', columns: cols, rows: t.rows.slice(0, 10).map(row => row.map(v => (v === null ? 'NaN' : v))) }] }))
    const desc = cols.map((c, j) => { const v = colVals(j); return [c, v.length, fmt(mean(v), 2), fmt(sampleStd(v), 2), fmt(Math.min(...v), 2), fmt(quantile(v, 0.25), 2), fmt(median(v), 2), fmt(quantile(v, 0.75), 2), fmt(Math.max(...v), 2)] })
    rec.f(() => ({ line: 3, note: 'describe() summarises each column. Compare mean with median to spot skew.', panels: [{ kind: 'table', title: 'df.describe()', columns: ['column', 'count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max'], rows: desc }] }))
    const miss = cols.map((_, j) => t.rows.filter(row => row[j] === null).length / t.rows.length)
    rec.f(() => ({ line: 4, note: `Missing share per column: ${cols.map((c, j) => `${c} ${fmt(miss[j] * 100, 0)}%`).join(', ')}.`, panels: [{ kind: 'bars', title: 'df.isna().mean()', domain: [0, 1], items: cols.map((c, j) => ({ label: c, value: miss[j], tone: miss[j] > 0 ? 'bad' : 'c0' })) }] }))
    cols.forEach((c, j) => {
      const v = colVals(j), lo = Math.min(...v), hi = Math.max(...v), B = +p.bins, w = (hi - lo) / B || 1
      const h = range(B).map(b => v.filter(x => x >= lo + b * w && (x < lo + (b + 1) * w || b === B - 1)).length)
      rec.f(() => ({ line: 5, note: `Histogram of ${c}: range ${fmt(lo, 1)} to ${fmt(hi, 1)}.`, row: [c, v.length, fmt(mean(v), 2), fmt(miss[j] * 100, 0) + '%'], panels: [{ kind: 'bars', title: `${c}`, items: h.map((cnt, b) => ({ label: fmt(lo + b * w, 0), value: cnt, tone: 'c0' })) }] }))
    })
    return { headline: `${t.rows.length} rows, ${cols.length} columns, ${fmt(mean(miss) * 100, 1)}% missing overall`, columns: ['column', 'non-null', 'mean', 'missing'] }
  },
  complexity: { time: 'O(n · d)', space: 'O(d)', note: 'Quartiles need a sort: O(n log n) per column.', model: n => n * Math.log2(n), sizes: [], gen: () => null },
}

// ============ Imputation ============
export const impute: Algo = {
  id: 'impute',
  name: 'Missing-value imputation',
  topics: ['M017'],
  data: 'table',
  params: [{ key: 'strategy', label: 'Strategy', type: 'select', default: 'median', options: [{ value: 'mean', label: 'mean' }, { value: 'median', label: 'median' }, { value: 'knn', label: 'KNN (k = 2)' }] }],
  presets: [{ id: 'people', name: 'Survey with gaps', make: s => missingTable(s, 10) }],
  code: [
    'imp = SimpleImputer(strategy)          # or KNNImputer(n_neighbors=2)',
    'for col in columns:',
    '    stat = strategy(col[not missing])   # learned on training rows only',
    '    col[missing] = stat',
  ],
  run(t: TableData, p, rec) {
    const rows = t.rows.map(row => row.slice())
    const missing: XY[] = []
    rows.forEach((row, i) => row.forEach((v, j) => { if (v === null) missing.push([i, j]) }))
    const view = (hi: XY[], title: string) => ({ kind: 'table' as const, title, columns: t.columns, rows: rows.map(row => row.map(v => (v === null ? 'NaN' : typeof v === 'number' ? r(v, 1) : v))), hiCells: hi })
    rec.f(() => ({ line: 1, note: `${missing.length} missing cells. Strategy: ${p.strategy}.`, panels: [view(missing, 'Before')] }))
    t.columns.forEach((c, j) => {
      const obs = t.rows.map(row => row[j]).filter((v): v is number => v !== null)
      const holes = missing.filter(m => m[1] === j)
      if (!holes.length) return
      if (p.strategy === 'knn') {
        holes.forEach(([i]) => {
          const others = t.rows.map((row, k2) => ({ k2, row })).filter(o => o.k2 !== i && o.row[j] !== null)
          // like KNNImputer: average the squared gaps over the columns both rows have, so gaps do not look like similarity
          const gap = (row: (number | null)[]) => { const both = t.columns.map((_, jj) => jj).filter(jj => row[jj] !== null && t.rows[i][jj] !== null); return both.length ? mean(both.map(jj => ((row[jj] as number) - (t.rows[i][jj] as number)) ** 2)) : Infinity }
          const d = others.map(o => ({ o, d: gap(o.row) })).filter(x => x.d < Infinity).sort((a, b) => a.d - b.d).slice(0, 2)
          if (!d.length) {
            const val = mean(obs)
            rows[i][j] = val
            rec.f(() => ({ line: 4, note: `Row ${i}, ${c}: no other row shares a known column with it, so fall back to the column mean ${fmt(val, 1)}.`, vars: { row: i, column: c, fill: fmt(val, 1) }, row: [c, `row ${i}`, fmt(val, 1)], panels: [view([[i, j]], 'Filling')] }))
            return
          }
          const val = mean(d.map(x => x.o.row[j] as number))
          rows[i][j] = val
          rec.f(() => ({ line: 4, note: `Row ${i}, ${c}: the most similar rows (${d.map(x => x.o.k2).join(', ')}) have ${d.map(x => x.o.row[j]).join(' and ')}, so fill ${fmt(val, 1)}.`, vars: { row: i, column: c, fill: fmt(val, 1) }, row: [c, `row ${i}`, fmt(val, 1)], panels: [view([[i, j]], 'Filling')] }))
        })
      } else {
        const stat = p.strategy === 'mean' ? mean(obs) : median(obs)
        holes.forEach(([i]) => (rows[i][j] = stat))
        rec.f(() => ({ line: 3, note: `${c}: ${p.strategy} of the ${obs.length} observed values is ${fmt(stat, 2)}. Fill ${holes.length} cell(s).`, vars: { column: c, [p.strategy as string]: fmt(stat, 2) }, row: [c, `${holes.length} cell(s)`, fmt(stat, 2)], panels: [view(holes, 'Filling')] }))
      }
    })
    rec.f(() => ({ line: 4, note: 'No gaps left. Median resists outliers; KNN uses the other columns; both can shrink natural variation.', panels: [view(missing, 'After')] }))
    return { headline: `${missing.length} cells imputed with ${p.strategy}`, columns: ['column', 'cells', 'fill value'] }
  },
  complexity: { time: 'O(n · d) simple, O(n² · d) KNN', space: 'O(n · d)', note: 'KNN imputation compares every row with every other.', model: n => n, sizes: [], gen: () => null },
}

// ============ Scaling ============
export const scaling: Algo = {
  id: 'scaling',
  name: 'Standard, min-max and robust scaling',
  topics: ['M019'],
  data: 'points',
  params: [{ key: 'method', label: 'Scaler', type: 'select', default: 'standard', options: [{ value: 'standard', label: 'StandardScaler' }, { value: 'minmax', label: 'MinMaxScaler' }, { value: 'robust', label: 'RobustScaler' }] }],
  presets: [
    { id: 'skew', name: 'Features on different scales', make: s => { const g = rng(s); return range(30).map(() => ({ x: r(40 + g.normal() * 12, 1), y: r(2 + g.normal() * 0.6, 2) })) } },
    { id: 'out', name: 'With an outlier', make: s => { const g = rng(s); const a = range(28).map(() => ({ x: r(40 + g.normal() * 10, 1), y: r(2 + g.normal() * 0.5, 2) })); a.push({ x: 160, y: 2.2 }); return a } },
  ],
  code: [
    'standard: z = (x - mean) / std',
    'minmax:   z = (x - min) / (max - min)',
    'robust:   z = (x - median) / IQR',
    'scaler.fit(X_train); X_test = scaler.transform(X_test)   # reuse train stats',
  ],
  run(pts: Pt[], p, rec) {
    const stats = (v: number[]) => p.method === 'standard' ? { c: mean(v), s: std(v) || 1 } : p.method === 'minmax' ? { c: Math.min(...v), s: Math.max(...v) - Math.min(...v) || 1 } : { c: median(v), s: quantile(v, 0.75) - quantile(v, 0.25) || 1 }
    const sx = stats(pts.map(q => q.x)), sy = stats(pts.map(q => q.y))
    const Z = pts.map(q => ({ x: (q.x - sx.c) / sx.s, y: (q.y - sy.c) / sy.s }))
    const e = extent(pts), ez = extent(Z)
    const span = Math.max(e.x[1] - e.x[0], e.y[1] - e.y[0]) / 2
    const cx = (e.x[0] + e.x[1]) / 2, cy = (e.y[0] + e.y[1]) / 2
    rec.f(() => ({ line: 4, note: `Raw features drawn on equal axes: x spans ${fmt(e.x[1] - e.x[0], 1)} while y spans ${fmt(e.y[1] - e.y[0], 2)}. Distance-based models would ignore y.`, panels: [{ kind: 'plane', title: 'Raw (equal axes)', x: [cx - span, cx + span], y: [cy - span, cy + span], points: pts2scene(pts, () => ({ c: -1, tone: 'c0' })) }] }))
    const line = p.method === 'standard' ? 1 : p.method === 'minmax' ? 2 : 3
    rec.f(() => ({ line, note: `Learned centre and scale: x (${fmt(sx.c, 2)}, ${fmt(sx.s, 2)}), y (${fmt(sy.c, 2)}, ${fmt(sy.s, 2)}).`, vars: { 'x centre': fmt(sx.c, 2), 'x scale': fmt(sx.s, 2), 'y centre': fmt(sy.c, 2), 'y scale': fmt(sy.s, 2) }, row: ['x', fmt(sx.c, 2), fmt(sx.s, 2)], panels: [] }))
    const sp2 = Math.max(Math.abs(ez.x[0]), Math.abs(ez.x[1]), Math.abs(ez.y[0]), Math.abs(ez.y[1]))
    rec.f(() => ({ line, note: 'After scaling both features live on comparable ranges.', row: ['y', fmt(sy.c, 2), fmt(sy.s, 2)], panels: [{ kind: 'plane', title: 'Scaled (equal axes)', x: [-sp2, sp2], y: [-sp2, sp2], points: Z.map(z => ({ x: z.x, y: z.y, c: -1, tone: 'c2' as const })) }] }))
    return { headline: `${p.method} scaling applied to 2 features`, columns: ['feature', 'centre', 'scale'] }
  },
  complexity: { time: 'O(n · d)', space: 'O(d)', note: 'Two passes: learn stats, then transform.', model: n => n, sizes: [], gen: () => null },
}

// ============ IQR outliers ============
export const iqr: Algo = {
  id: 'iqr',
  name: 'IQR outlier detection',
  topics: ['M020'],
  data: 'values',
  params: [{ key: 'k', label: 'Fence multiplier', type: 'range', min: 0.5, max: 3, step: 0.1, default: 1.5 }],
  presets: [{ id: 'v', name: 'Exam scores with typos', make: s => values1d(30, s) }],
  code: [
    'q1, q3 = X.quantile([0.25, 0.75])',
    'iqr = q3 - q1',
    'low, high = q1 - k * iqr, q3 + k * iqr',
    'flags = (X < low) | (X > high)',
  ],
  run(v: number[], p, rec) {
    const q1 = quantile(v, 0.25), q3 = quantile(v, 0.75), q = q3 - q1, lo = q1 - +p.k * q, hi = q3 + +p.k * q, md = median(v)
    const g = rng(2), jit = v.map(() => g.next() * 0.8 - 0.4)
    const ex = extent(v.map(x => ({ x, y: 0 }))).x
    const box = (stage: number): PlanePanel => ({
      kind: 'plane', bare: 'y', x: ex, y: [-1.5, 1.5], xLabel: 'value (dots are spread up and down only to keep them apart)',
      rects: stage >= 1 ? [{ x1: q1, x2: q3, y1: -0.6, y2: 0.6, tone: 'c0', fill: true, o: 0.15 }] : [],
      lines: [...(stage >= 1 ? [{ x1: md, y1: -0.6, x2: md, y2: 0.6, tone: 'c0' as const, w: 2 }] : []), ...(stage >= 2 ? [{ x1: lo, y1: -1.2, x2: lo, y2: 1.2, tone: 'bad' as const, dash: true }, { x1: hi, y1: -1.2, x2: hi, y2: 1.2, tone: 'bad' as const, dash: true }] : [])],
      points: v.map((x, i) => ({ x, y: jit[i], c: -1, tone: stage >= 3 && (x < lo || x > hi) ? 'bad' as const : 'ink' as const, r: stage >= 3 && (x < lo || x > hi) ? 6 : 3.5, label: stage >= 3 && (x < lo || x > hi) ? String(x) : undefined })),
    })
    rec.f(() => ({ line: 1, note: `Quartiles: Q1 = ${fmt(q1, 2)}, median = ${fmt(md, 2)}, Q3 = ${fmt(q3, 2)}.`, vars: { q1: fmt(q1, 2), q3: fmt(q3, 2) }, panels: [box(1)] }))
    rec.f(() => ({ line: 2, note: `The middle half of the data spans IQR = ${fmt(q, 2)}.`, vars: { iqr: fmt(q, 2) }, panels: [box(1)] }))
    rec.f(() => ({ line: 3, note: `Fences at ${fmt(lo, 2)} and ${fmt(hi, 2)}.`, vars: { low: fmt(lo, 2), high: fmt(hi, 2) }, panels: [box(2)] }))
    const flagged = v.filter(x => x < lo || x > hi)
    flagged.forEach(x => rec.f(() => ({ line: 4, note: `${x} is outside the fences.`, row: [x, x < lo ? 'below low' : 'above high'], panels: [box(3)] })))
    rec.f(() => ({ line: 4, note: `${flagged.length} value(s) flagged. Flag first, then decide: typo, rare event or real signal?`, panels: [box(3)] }))
    return { headline: `${flagged.length} outlier(s) outside [${fmt(lo, 1)}, ${fmt(hi, 1)}]`, metrics: { Q1: fmt(q1, 2), Q3: fmt(q3, 2), IQR: fmt(q, 2) }, columns: ['value', 'side'] }
  },
  complexity: { time: 'O(n log n) (sort for quantiles)', space: 'O(n)', note: 'Quantiles need sorted values.', model: n => n * Math.log2(n), sizes: [], gen: () => null },
}

// ============ Categorical encoding ============
export const encoding: Algo = {
  id: 'encoding',
  name: 'Categorical encoding',
  topics: ['M018'],
  data: 'none',
  params: [
    { key: 'method', label: 'Encoder', type: 'select', default: 'onehot', options: [{ value: 'onehot', label: 'One-hot' }, { value: 'ordinal', label: 'Ordinal' }, { value: 'target', label: 'Target (mean) encoding' }] },
    { key: 'cities', label: 'City column (comma-separated)', type: 'text', default: 'Chennai, Salem, Erode, Chennai, Salem, Chennai, Coimbatore, Erode' },
  ],
  presets: [{ id: 'c', name: 'Cities in Tamil Nadu', make: () => null }],
  code: [
    "cats = sorted(df['city'].unique())",
    'onehot:  one 0/1 column per category',
    'ordinal: category -> integer (implies an order!)',
    'target:  category -> mean of y for that category (fit on train only)',
  ],
  run(_d, p, rec) {
    const vals = String(p.cities).split(',').map(s => s.trim()).filter(Boolean)
    const cats = Array.from(new Set(vals)).sort()
    const y = vals.map((_, i) => [3, 5, 4, 6, 2, 7, 5, 4, 6, 3][i % 10])
    rec.f(() => ({ line: 1, note: `${vals.length} rows, ${cats.length} categories: ${cats.join(', ')}.`, panels: [{ kind: 'table', title: 'Input', columns: ['city', 'y'], rows: vals.map((v, i) => [v, y[i]]) }] }))
    if (p.method === 'onehot') {
      vals.forEach((v, i) => { if (i < 6) rec.f(() => ({ line: 2, note: `Row ${i} (${v}) gets a 1 in its own column and 0 elsewhere.`, row: [v, cats.map(c => (c === v ? 1 : 0)).join(' ')], panels: [{ kind: 'table', columns: ['city', ...cats.map(c => `city_${c}`)], rows: vals.slice(0, i + 1).map(vv => [vv, ...cats.map(c => (c === vv ? 1 : 0))]), hiRows: [i] }] })) })
      rec.f(() => ({ line: 2, note: `One-hot adds ${cats.length} columns. With many categories it gets wide and sparse.`, panels: [{ kind: 'table', columns: ['city', ...cats.map(c => `city_${c}`)], rows: vals.map(vv => [vv, ...cats.map(c => (c === vv ? 1 : 0))]) }] }))
    } else if (p.method === 'ordinal') {
      rec.f(() => ({ line: 3, note: `Ordinal codes ${cats.map((c, i) => `${c}→${i}`).join(', ')}. A model may wrongly read ${cats[cats.length - 1]} as "bigger" than ${cats[0]}.`, row: ['mapping', cats.map((c, i) => `${c}=${i}`).join(', ')], panels: [{ kind: 'table', columns: ['city', 'city_code'], rows: vals.map(vv => [vv, cats.indexOf(vv)]) }] }))
    } else {
      const m = Object.fromEntries(cats.map(c => [c, mean(vals.map((v, i) => (v === c ? y[i] : NaN)).filter(Number.isFinite))]))
      cats.forEach(c => rec.f(() => ({ line: 4, note: `${c}: mean y = ${fmt(m[c], 2)}.`, row: [c, fmt(m[c], 2)], panels: [{ kind: 'bars', title: 'Mean of y per city', items: cats.map(cc => ({ label: cc, value: m[cc], tone: cc === c ? 'accent' : 'c0' })) }] })))
      rec.f(() => ({ line: 4, note: 'Target encoding is compact but leaks y unless it is fitted inside each CV fold.', panels: [{ kind: 'table', columns: ['city', 'city_te'], rows: vals.map(vv => [vv, r(m[vv], 2)]) }] }))
    }
    return { headline: `${cats.length} categories encoded with ${p.method}`, columns: ['category', 'encoding'] }
  },
  complexity: { time: 'O(n)', space: 'O(n · categories) for one-hot', note: 'One-hot width grows with the number of categories.', model: n => n, sizes: [], gen: () => null },
}

// ============ SelectKBest ============
export function selectData(seed: number) {
  const g = rng(seed), useful = [0, 3, 5], y = range(80).map(i => i % 2)
  return { useful, y, X: y.map(c => range(8).map(j => g.normal() + (useful.includes(j) ? (c ? 1 : -1) * (j === 0 ? 1.2 : j === 3 ? 0.8 : 0.5) : 0))) }
}
export const selectk: Algo = {
  id: 'selectk',
  name: 'Feature selection (SelectKBest)',
  topics: ['M022'],
  data: 'none',
  params: [{ key: 'k', label: 'k features to keep', type: 'range', min: 1, max: 8, step: 1, default: 3 }, { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 9 }],
  presets: [{ id: 'f', name: '8 features, 3 informative', make: () => null }],
  code: [
    'for j in features:',
    '    F[j] = between-class variance / within-class variance   # ANOVA F',
    'keep = top k features by F',
  ],
  run(_d, p, rec) {
    const n = 80, d = 8, { X, y, useful } = selectData(+p.seed)
    const F = range(d).map(j => {
      const a = X.filter((_, i) => y[i] === 0).map(row => row[j]), b = X.filter((_, i) => y[i] === 1).map(row => row[j]), all = X.map(row => row[j])
      const m = mean(all), between = a.length * (mean(a) - m) ** 2 + b.length * (mean(b) - m) ** 2
      const within = a.reduce((s, v) => s + (v - mean(a)) ** 2, 0) + b.reduce((s, v) => s + (v - mean(b)) ** 2, 0)
      return between / (within / (n - 2))
    })
    const scores: number[] = []
    F.forEach((f, j) => { scores.push(f); const snap = scores.slice(); rec.f(() => ({ line: 2, note: `Feature x${j}: F = ${fmt(f, 2)}${useful.includes(j) ? ' (truly informative)' : ''}.`, vars: { j, F: fmt(f, 2) }, row: [`x${j}`, fmt(f, 2), useful.includes(j) ? 'yes' : 'no'], panels: [{ kind: 'bars', title: 'ANOVA F score', items: snap.map((s, jj) => ({ label: `x${jj}`, value: s, tone: 'c0', hi: jj === j })) }] })) })
    const keep = range(d).sort((a, b) => F[b] - F[a]).slice(0, +p.k)
    rec.f(() => ({ line: 3, note: `Keep ${keep.map(j => `x${j}`).join(', ')}. Run selection inside CV, or it leaks (see M023).`, panels: [{ kind: 'bars', title: 'Kept features in gold', items: F.map((s, j) => ({ label: `x${j}`, value: s, tone: keep.includes(j) ? 'accent' : 'muted' })) }] }))
    return { headline: `Kept ${keep.map(j => `x${j}`).join(', ')}`, columns: ['feature', 'F', 'informative'] }
  },
  complexity: { time: 'O(n · d)', space: 'O(d)', note: 'One pass per feature.', model: n => n, sizes: [], gen: () => null },
}

// ============ Leakage demo ============
export const leakage: Algo = {
  id: 'leakage',
  name: 'Data leakage: selection outside CV',
  topics: ['M023'],
  data: 'none',
  params: [{ key: 'features', label: 'Noise features', type: 'range', min: 50, max: 400, step: 50, default: 200 }, { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 1 }],
  presets: [{ id: 'noise', name: 'Pure noise, random labels', make: () => null }],
  code: [
    'X, y = pure noise, random labels         # true accuracy is 50%',
    'WRONG: keep = top_10_by_correlation(X, y); cv_score(model, X[:, keep], y)',
    'RIGHT: pipe = make_pipeline(SelectKBest(k=10), model); cv_score(pipe, X, y)',
  ],
  run(_d, p, rec) {
    const g = rng(+p.seed), n = 60, d = +p.features
    const X = range(n).map(() => range(d).map(() => g.normal())), y = range(n).map(() => (g.next() < 0.5 ? 1 : 0))
    const corr = (rows: number[], j: number) => { const a = rows.map(i => X[i][j]), b = rows.map(i => y[i]), ma = mean(a); return Math.abs(mean(a.map((v, k) => (v - ma) * b[k]))) / ((std(a) * std(b)) || 1) }
    const top = (rows: number[]) => { const c = range(d).map(j => corr(rows, j)); return range(d).sort((a, b) => c[b] - c[a]).slice(0, 10) }
    const cv = (pick: (tr: number[]) => number[]) => {
      const fid = range(n).map(i => i % 5)
      return mean(range(5).map(f => {
        const tr = range(n).filter(i => fid[i] !== f), va = range(n).filter(i => fid[i] === f), keep = pick(tr)
        const w = logisticFit(tr.map(i => keep.map(j => X[i][j])), tr.map(i => y[i]))
        return mean(va.map(i => ((logisticProba(w, keep.map(j => X[i][j])) >= 0.5 ? 1 : 0) === y[i] ? 1 : 0)))
      }))
    }
    rec.f(() => ({ line: 1, note: `${d} features of random noise and coin-flip labels. Any honest method should score about 50%.`, panels: [] }))
    const leakKeep = top(range(n))
    const wrong = cv(() => leakKeep)
    rec.f(() => ({ line: 2, note: `Selecting features on ALL rows, then cross-validating: ${fmt(wrong * 100, 1)}%. The test folds already influenced the selection.`, row: ['select outside CV', `${fmt(wrong * 100, 1)}%`], panels: [{ kind: 'bars', title: 'CV accuracy', domain: [0, 1], items: [{ label: 'leaky', value: wrong, tone: 'bad' }] }] }))
    const right = cv(tr => top(tr))
    rec.f(() => ({ line: 3, note: `Selecting inside each fold (a Pipeline): ${fmt(right * 100, 1)}%, close to the honest 50%.`, row: ['select inside CV (Pipeline)', `${fmt(right * 100, 1)}%`], panels: [{ kind: 'bars', title: 'CV accuracy', domain: [0, 1], items: [{ label: 'leaky', value: wrong, tone: 'bad' }, { label: 'pipeline', value: right, tone: 'good' }] }] }))
    return { headline: `Leaky CV ${fmt(wrong * 100, 1)}% vs honest ${fmt(right * 100, 1)}% on pure noise`, columns: ['method', 'CV accuracy'] }
  },
  complexity: { time: 'O(folds · d · n)', space: 'O(n · d)', note: 'Correct pipelines redo selection per fold.', model: n => n, sizes: [], gen: () => null },
}

