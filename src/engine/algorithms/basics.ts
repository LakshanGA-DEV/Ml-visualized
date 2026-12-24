// Visualizers for the ideas every other topic builds on: supervised and unsupervised learning, regression against
// classification, parameters against hyperparameters, and a log that makes a run repeatable.
import { blobs, moons, twoClassOverlap, wave } from '../datasets'
import { dist2, extent, lstsq, mean, polyEval, polyRow, range, regionGrid, rng, sampleCurve } from '../math'
import { autoScaler, kmeansFit, knnPredict, labels, logisticClassifier, logisticFit, logisticProba, nClassesOf, SCALE_NOTE, toXY } from '../models'
import { classLegend, fmt, pts2scene } from '../scene'
import type { Algo, BarsPanel, PlanePanel, PPoint, Pt, TablePanel, XY } from '../types'

// ============ Supervised learning ============
/** Which rows the model may learn from, and which are kept back as new questions. */
export function heldOut(n: number, share: number, seed: number) {
  const order = rng(seed).shuffle(range(n)), m = Math.min(n - 1, Math.max(1, Math.round(n * share)))
  return { fresh: order.slice(0, m), known: order.slice(m) }
}
export const supervised: Algo = {
  id: 'supervised',
  name: 'Supervised learning: learn from answers, then predict',
  topics: ['M003'],
  data: 'labeled',
  params: [
    { key: 'share', label: 'Share kept as new questions', type: 'range', min: 0.1, max: 0.5, step: 0.05, default: 0.3 },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 3 },
  ],
  presets: [{ id: 'two', name: 'Two overlapping classes', make: s => twoClassOverlap(60, s, 1.9) }, { id: 'three', name: 'Three classes', make: s => blobs(60, 3, s, 1.1) }],
  code: [
    'X_known, y_known = examples with their answers',
    'model = LogisticRegression()',
    'model.fit(X_known, y_known)              # study with the answer key open',
    'X_new                                    # new questions, no answers',
    'y_pred = model.predict(X_new)',
    'mean(y_pred == y_new)                    # now open the answer key',
  ],
  run(pts: Pt[], p, rec) {
    const n = pts.length, y = labels(pts), k = nClassesOf(pts), e = extent(pts), sc = autoScaler(toXY(pts)), { fresh, known } = heldOut(n, +p.share, +p.seed)
    const isNew = new Set(fresh)
    const dots = (show: 'known' | 'question' | 'answer' | 'marked', guess: number[] = []): PPoint[] => pts.flatMap((q, i): PPoint[] => {
      if (!isNew.has(i)) return [{ x: q.x, y: q.y, c: y[i], o: show === 'known' ? 1 : 0.28 }]
      if (show === 'known') return []
      if (show === 'question') return [{ x: q.x, y: q.y, tone: 'ink', r: 5.5, label: '?' }]
      const g = guess[fresh.indexOf(i)]
      return [{ x: q.x, y: q.y, c: g, r: 6, ring: show === 'marked' && g !== y[i] ? 'bad' : 'ink' }]
    })
    const view = (points: PlanePanel['points'], region?: PlanePanel['region']): PlanePanel => ({ kind: 'plane', x: e.x, y: e.y, legend: classLegend(k), points, region: region && { ...region, o: 0.2 } })
    rec.f(() => ({ line: 1, note: `${known.length} example(s) come with their answer: position is the question, colour and shape are the answer.`, vars: { examples: known.length, 'new questions': fresh.length }, panels: [view(dots('known'))] }))
    // the same model, given more and more answered examples
    const byClass = range(k).map(c => known.filter(i => y[i] === c)), mixed = range(known.length).flatMap(r => byClass.flatMap(g => (r < g.length ? [g[r]] : [])))
    const sizes = [...new Set([2 * k, 4 * k, 8 * k, known.length].map(v => Math.min(v, known.length)))]
    let model: (x: number[]) => number = () => 0
    for (const m of sizes) {
      const use = mixed.slice(0, m), f = logisticClassifier(use.map(i => sc.apply([pts[i].x, pts[i].y])), use.map(i => y[i]), k)
      model = f
      const acc = mean(known.map(i => (f(sc.apply([pts[i].x, pts[i].y])) === y[i] ? 1 : 0))), inUse = new Set(use)
      rec.f(() => ({
        line: 3, note: `After ${m} answered example(s) the model draws this rule. It agrees with ${fmt(100 * acc, 1)}% of all known answers.${m === sizes[0] && sc.on ? SCALE_NOTE : ''}`,
        vars: { 'examples used': m, 'training accuracy': `${fmt(100 * acc, 1)}%` }, row: ['fit', m, `${fmt(100 * acc, 1)}%`],
        panels: [view(pts.flatMap((q, i) => (isNew.has(i) ? [] : [{ x: q.x, y: q.y, c: y[i], o: inUse.has(i) ? 1 : 0.28, r: inUse.has(i) ? 5 : 4 }])), regionGrid(e.x, e.y, (a, b) => f(sc.apply([a, b])), 44, 30))],
      }))
    }
    const region = regionGrid(e.x, e.y, (a, b) => model(sc.apply([a, b])), 44, 30), guess = fresh.map(i => model(sc.apply([pts[i].x, pts[i].y])))
    rec.f(() => ({ line: 4, note: `${fresh.length} new question(s) arrive. The model has never seen them, and their answers stay hidden.`, vars: { 'X_new.shape': `(${fresh.length}, 2)` }, panels: [view(dots('question'), region)] }))
    rec.f(() => ({ line: 5, note: 'Each new point gets the answer of the region it falls into.', vars: { 'y_pred[:5]': guess.slice(0, 5).join(', ') }, panels: [view(dots('answer', guess), region)] }))
    const right = guess.filter((g, j) => g === y[fresh[j]]).length, score = right / fresh.length
    rec.f(() => ({ line: 6, note: `Answer key open: ${right} of ${fresh.length} new answers are right (${fmt(100 * score, 1)}%). Red rings mark the mistakes. This score is the honest one.`, vars: { right, wrong: fresh.length - right, accuracy: `${fmt(100 * score, 1)}%` }, row: ['new questions', fresh.length, `${fmt(100 * score, 1)}%`], panels: [view(dots('marked', guess), region)] }))
    return { headline: `${right} of ${fresh.length} new questions answered correctly`, metrics: { 'accuracy on new rows': `${fmt(100 * score, 1)}%`, 'examples learned from': known.length }, columns: ['step', 'rows', 'accuracy'] }
  },
  complexity: { time: 'cost(fit) + O(new rows)', space: 'O(n · d)', note: 'Learning is the expensive part; answering is cheap for this model.', model: n => n, sizes: [200, 400, 800, 1600], gen: (n, s) => twoClassOverlap(n, s) },
}

// ============ Unsupervised learning ============
export const unsupervised: Algo = {
  id: 'unsup',
  name: 'Unsupervised learning: groups, directions, rare points',
  topics: ['M004'],
  data: 'points',
  params: [
    { key: 'k', label: 'Groups to look for', type: 'range', min: 2, max: 5, step: 1, default: 3 },
    { key: 'rare', label: 'Rare points to flag', type: 'range', min: 1, max: 8, step: 1, default: 3 },
  ],
  presets: [
    { id: 'mix', name: 'Three groups and three strays', make: s => [...blobs(54, 3, s, 0.55, false), { x: 0.4, y: 0.3 }, { x: 5.6, y: -4.6 }, { x: -5.4, y: 4.9 }] },
    { id: 'noise', name: 'Pure noise (no real groups)', make: s => { const g = rng(s); return range(57).map(() => ({ x: +(g.next() * 8 - 4).toFixed(2), y: +(g.next() * 8 - 4).toFixed(2) })) } },
  ],
  code: [
    'X                                        # positions only, no y',
    'labels = KMeans(n_clusters=k).fit_predict(X)            # groups',
    'v = PCA(n_components=1).fit(X).components_[0]            # direction',
    'd = NearestNeighbors(n_neighbors=5).kneighbors()[0][:, 4]   # distance to the 5th neighbour',
    'rare = argsort(d)[-m:]                   # loneliest points',
    'no answer key: judge the result yourself',
  ],
  run(pts: Pt[], p, rec) {
    const n = pts.length, e = extent(pts), k = Math.min(+p.k, n), { lab, C, inertia } = kmeansFit(pts, k)
    const view = (points: PlanePanel['points'], extra: Partial<PlanePanel> = {}): PlanePanel => ({ kind: 'plane', x: e.x, y: e.y, points, ...extra })
    const grey = pts.map(q => ({ x: q.x, y: q.y, c: -1, tone: 'c0' as const }))
    rec.f(() => ({ line: 1, note: `${n} points and not a single answer. Is there any structure in them?`, vars: { 'X.shape': `(${n}, 2)`, y: 'none' }, panels: [view(grey)] }))
    const cross = C.map(c => ({ x: c[0], y: c[1], tone: 'accent' as const, r: 7, ring: 'ink' as const }))
    rec.f(() => ({ line: 2, note: `Groups: k-means puts each point with its nearest centre. You asked for ${k} groups, so you get ${k}, real or not.`, vars: { groups: k, inertia: fmt(inertia, 2) }, row: ['groups', `${k} clusters`, `inertia ${fmt(inertia, 2)}`], panels: [view([...pts.map((q, i) => ({ x: q.x, y: q.y, c: lab[i] })), ...cross])] }))
    // direction of most spread, from the 2 × 2 covariance matrix in closed form
    const mx = mean(pts.map(q => q.x)), my = mean(pts.map(q => q.y)), sxx = mean(pts.map(q => (q.x - mx) ** 2)), syy = mean(pts.map(q => (q.y - my) ** 2)), sxy = mean(pts.map(q => (q.x - mx) * (q.y - my)))
    const half = (sxx + syy) / 2, gap = Math.hypot((sxx - syy) / 2, sxy), angle = Math.atan2(2 * sxy, sxx - syy) / 2, v = [Math.cos(angle), Math.sin(angle)], share = half > 1e-12 ? (half + gap) / (2 * half) : 1
    const reach = Math.max(e.x[1] - e.x[0], e.y[1] - e.y[0]) / 2, axis = { x1: mx - v[0] * reach, y1: my - v[1] * reach, x2: mx + v[0] * reach, y2: my + v[1] * reach, tone: 'accent' as const, w: 3 }
    rec.f(() => ({ line: 3, note: `Directions: the cloud is widest along this line, which holds ${fmt(100 * share, 1)}% of the total spread.`, vars: { direction: `(${fmt(v[0])}, ${fmt(v[1])})`, 'share of spread': `${fmt(100 * share, 1)}%` }, row: ['directions', `(${fmt(v[0], 2)}, ${fmt(v[1], 2)})`, `${fmt(100 * share, 1)}% of the spread`], panels: [view(grey, { lines: [axis] })] }))
    const q = Math.min(5, n - 1), lonely = pts.map((a, i) => Math.sqrt(pts.map((b, j) => (i === j ? Infinity : dist2(a.x, a.y, b.x, b.y))).sort((s, t) => s - t)[q - 1]))
    const order = range(n).sort((a, b) => lonely[b] - lonely[a]), rare = new Set(order.slice(0, Math.min(+p.rare, n)))
    rec.f(() => ({ line: 4, note: `Rare points: measure how far each point is from its ${q}th neighbour. Bigger dots are lonelier.`, vars: { 'largest distance': fmt(lonely[order[0]], 2), 'typical distance': fmt(lonely[order[n >> 1]], 2) }, panels: [view(pts.map((a, i) => ({ x: a.x, y: a.y, c: -1, tone: 'c0' as const, r: 3 + (7 * lonely[i]) / (lonely[order[0]] || 1) })))] }))
    rec.f(() => ({ line: 5, note: `The ${rare.size} loneliest point(s) are flagged. Unusual does not mean wrong.`, vars: { flagged: [...rare].join(', ') }, row: ['rare points', [...rare].map(i => `#${i}`).join(', '), `distance ${fmt(lonely[order[0]], 2)} against ${fmt(lonely[order[n >> 1]], 2)}`], panels: [view(pts.map((a, i) => ({ x: a.x, y: a.y, c: -1, tone: rare.has(i) ? 'bad' as const : 'c0' as const, r: rare.has(i) ? 7 : 4, ring: rare.has(i) ? 'ink' as const : undefined })))] }))
    rec.f(() => ({ line: 6, note: 'Three kinds of structure from the same points: groups (colour and shape), a main direction (gold line) and rare points (red rings). Nobody can mark this as right or wrong for you.', panels: [view(pts.map((a, i) => ({ x: a.x, y: a.y, c: lab[i], ring: rare.has(i) ? 'bad' as const : undefined, r: rare.has(i) ? 7 : 4 })), { lines: [axis] })] }))
    return { headline: `${k} groups, one main direction, ${rare.size} rare point${rare.size === 1 ? '' : 's'}, no answer key`, metrics: { groups: k, 'share of spread': `${fmt(100 * share, 1)}%`, flagged: rare.size }, columns: ['looking for', 'found', 'measure'] }
  },
  complexity: { time: 'O(n²) for the neighbours', space: 'O(n)', note: 'K-means and the direction are linear in n; comparing all pairs of points is not.', model: n => n * n, sizes: [100, 200, 400, 800], gen: (n, s) => blobs(n, 3, s, 0.7, false) },
}

// ============ Regression or classification ============
export const markData = (seed: number) => { const g = rng(seed); return range(26).map(i => { const h = +(0.4 + i * 0.36 + g.next() * 0.3).toFixed(2); return { h, mark: Math.round(Math.max(4, Math.min(99, 14 + 7.6 * h + g.normal() * 8))) } }) }
export const regcls: Algo = {
  id: 'regcls',
  name: 'Regression or classification? Same data, two questions',
  topics: ['M008'],
  data: 'none',
  params: [
    { key: 'hours', label: 'New student: hours studied', type: 'range', min: 1, max: 9, step: 0.5, default: 4.5 },
    { key: 'cut', label: 'Pass mark', type: 'range', min: 35, max: 65, step: 5, default: 40 },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 7 },
  ],
  presets: [{ id: 'm', name: '26 students: hours and marks', make: () => null }],
  code: [
    "marks  = df['marks']                     # a number on a scale",
    'reg = LinearRegression().fit(hours, marks)',
    'passed = marks >= pass_mark              # a name from a list: 0 or 1',
    'clf = LogisticRegression().fit(hours, passed)',
    'reg.predict(new)                         # how many marks?',
    'clf.predict_proba(new)                   # pass or fail?',
  ],
  run(_d, p, rec) {
    const D = markData(+p.seed), cut = +p.cut, at = +p.hours, X = D.map(d => [d.h]), y = D.map(d => (d.mark >= cut ? 1 : 0))
    const [b, w] = lstsq(D.map(d => [1, d.h]), D.map(d => d.mark)), line = (h: number) => b + w * h, mae = mean(D.map(d => Math.abs(d.mark - line(d.h))))
    const lw = logisticFit(X, y), prob = (h: number) => logisticProba(lw, [h]), acc = mean(D.map((d, i) => ((prob(d.h) >= 0.5 ? 1 : 0) === y[i] ? 1 : 0))), x: XY = [0, 10.4]
    const left = (o: { fit?: boolean; ask?: boolean } = {}): PlanePanel => ({ kind: 'plane', title: 'How many marks?', x, y: [0, 105], xLabel: 'hours', yLabel: 'marks', paths: o.fit ? [{ pts: [[x[0], line(x[0])], [x[1], line(x[1])]], tone: 'accent', w: 2.5 }] : [], lines: o.ask ? [{ x1: at, y1: 0, x2: at, y2: line(at), tone: 'good', dash: true }, { x1: 0, y1: line(at), x2: at, y2: line(at), tone: 'good', dash: true }] : [], points: [...D.map(d => ({ x: d.h, y: d.mark, c: 0 })), ...(o.ask ? [{ x: at, y: line(at), tone: 'good' as const, r: 7, ring: 'ink' as const, label: fmt(line(at), 1) }] : [])] })
    const right = (o: { data?: boolean; fit?: boolean; ask?: boolean } = {}): PlanePanel => ({ kind: 'plane', title: 'Pass or fail?', x, y: [-0.12, 1.12], xLabel: 'hours', yLabel: 'P(pass)', paths: o.fit ? [{ pts: sampleCurve(x, prob, 60), tone: 'accent', w: 2.5 }] : [], lines: o.ask ? [{ x1: at, y1: -0.12, x2: at, y2: prob(at), tone: 'good', dash: true }, { x1: 0, y1: prob(at), x2: at, y2: prob(at), tone: 'good', dash: true }] : [], points: [...(o.data ? D.map((d, i) => ({ x: d.h, y: y[i], c: y[i] })) : []), ...(o.ask ? [{ x: at, y: prob(at), tone: 'good' as const, r: 7, ring: 'ink' as const, label: fmt(prob(at), 2) }] : [])] })
    rec.f(() => ({ line: 1, note: `${D.length} students. The answer is a mark: 70 is 10 more than 60, so the distance between two answers means something.`, vars: { students: D.length }, panels: [left(), right()] }))
    rec.f(() => ({ line: 2, note: `Regression draws a line through the numbers: marks = ${fmt(w, 2)} × hours + ${fmt(b, 2)}. It is off by ${fmt(mae, 1)} marks on average.`, vars: { slope: fmt(w, 2), intercept: fmt(b, 2), MAE: fmt(mae, 1) }, row: ['regression', 'a number', `MAE ${fmt(mae, 1)} marks`], panels: [left({ fit: true }), right()] }))
    rec.f(() => ({ line: 3, note: `Now ask something else: ${cut} marks or more? Every answer becomes one of two names, and ${y.filter(Boolean).length} of ${D.length} students passed.`, vars: { 'pass mark': cut, passed: y.filter(Boolean).length }, panels: [left({ fit: true }), right({ data: true })] }))
    rec.f(() => ({ line: 4, note: `Classification fits the chance of passing. It names ${fmt(100 * acc, 1)}% of these students correctly.`, vars: { accuracy: `${fmt(100 * acc, 1)}%` }, row: ['classification', 'a category', `accuracy ${fmt(100 * acc, 1)}%`], panels: [left({ fit: true }), right({ data: true, fit: true })] }))
    rec.f(() => ({ line: 5, note: `A new student studied ${fmt(at, 1)} hours. Regression answers with a number: ${fmt(line(at), 1)} marks.`, vars: { hours: fmt(at, 1), marks: fmt(line(at), 1) }, panels: [left({ fit: true, ask: true }), right({ data: true, fit: true })] }))
    rec.f(() => ({ line: 6, note: `Classification answers with a category: P(pass) = ${fmt(prob(at), 2)}, so "${prob(at) >= 0.5 ? 'pass' : 'fail'}". Same student, same input, two different questions.`, vars: { 'P(pass)': fmt(prob(at), 2), answer: prob(at) >= 0.5 ? 'pass' : 'fail' }, panels: [left({ fit: true, ask: true }), right({ data: true, fit: true, ask: true })] }))
    return { headline: `${fmt(at, 1)} hours: ${fmt(line(at), 1)} marks, or a ${fmt(100 * prob(at), 0)}% chance to pass`, metrics: { MAE: fmt(mae, 2), accuracy: `${fmt(100 * acc, 1)}%`, slope: fmt(w, 3), intercept: fmt(b, 3), 'P(pass)': fmt(prob(at), 3) }, columns: ['question', 'answer', 'measured with'] }
  },
  complexity: { time: 'one fit per question', space: 'O(n)', note: 'The data is the same; the target decides which model and which score you need.', model: n => n, sizes: [], gen: () => null },
}

// ============ Parameters and hyperparameters ============
/** Every third row is kept for validation. */
export const isValidation = (i: number) => i % 3 === 1
export const knobData = (seed: number) => wave(24, seed, 0.6)
const ALPHAS = [1000, 10, 1, 0.1, 0.01, 0.001]
export const knobs: Algo = {
  id: 'knobs',
  name: 'Parameters are learned, hyperparameters are set',
  topics: ['M010'],
  data: 'points',
  params: [{ key: 'degree', label: 'Degree (also a hyperparameter)', type: 'range', min: 2, max: 9, step: 1, default: 9 }],
  presets: [{ id: 'wave', name: 'Noisy wave', make: knobData }],
  code: [
    'for alpha in [1000, 10, 1, 0.1, 0.01, 0.001]:     # hyperparameter: you set it',
    '    model = Ridge(alpha=alpha).fit(P(X_tr), y_tr)',
    '    model.coef_, model.intercept_        # parameters: fit() finds them',
    '    err[alpha] = mse(y_va, model.predict(P(X_va)))',
    'best = argmin err                        # chosen on validation rows',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), [lo, hi] = e.x, sc = (x: number) => ((x - lo) / (hi - lo)) * 2 - 1, va = pts.filter((_, i) => isValidation(i)), tr = pts.filter((_, i) => !isValidation(i)), deg = Math.min(+p.degree, Math.max(1, tr.length - 1))
    const runs: { a: number; w: number[]; tr: number; va: number }[] = []
    const err = (w: number[], S: Pt[]) => mean(S.map(q => (q.y - polyEval(w, sc(q.x))) ** 2))
    const fits = ALPHAS.map(a => { const w = lstsq(tr.map(q => polyRow(sc(q.x), deg)), tr.map(q => q.y), a); return { a, w, tr: err(w, tr), va: err(w, va) } })
    const top = Math.max(...fits.flatMap(f => f.w.map(Math.abs)), 1e-6), yTop = Math.max(...fits.map(f => Math.max(f.tr, f.va)), 1e-9) * 1.1
    const curve = (w: number[]): PlanePanel => ({ kind: 'plane', title: 'Fitted curve', x: e.x, y: e.y, legend: [{ tone: 'c0', label: 'training' }, { tone: 'c1', label: 'validation' }], paths: [{ pts: sampleCurve(e.x, x => Math.max(e.y[0] - 5, Math.min(e.y[1] + 5, polyEval(w, sc(x)))), 90), tone: 'accent', w: 2.5 }], points: [...tr.map(q => ({ x: q.x, y: q.y, c: 0 })), ...va.map(q => ({ x: q.x, y: q.y, c: 1 }))] })
    const bars = (w: number[]): BarsPanel => ({ kind: 'bars', title: 'Learned parameters', domain: [-top, top], fmt: 2, items: w.map((v, j) => ({ label: j ? `w${j}` : 'bias', value: v, tone: j ? 'c0' : 'muted' })) })
    const errs = (mark = -1): PlanePanel => ({ kind: 'plane', title: 'Error against the knob', x: [-3.4, 3.4], y: [0, yTop], xLabel: 'log10(alpha)', yLabel: 'MSE', legend: [{ tone: 'c0', label: 'training' }, { tone: 'c1', label: 'validation' }], paths: [{ pts: runs.map(q => [Math.log10(q.a), q.tr]), tone: 'c0', w: 2 }, { pts: runs.map(q => [Math.log10(q.a), q.va]), tone: 'c1', w: 2 }], points: runs.flatMap((q, i) => [{ x: Math.log10(q.a), y: q.tr, c: 0 }, { x: Math.log10(q.a), y: q.va, c: 1, ring: i === mark ? 'accent' as const : undefined, r: i === mark ? 7 : 4 }]) })
    for (const f of fits) {
      const first = runs.length === 0
      rec.f(() => ({ line: 1, note: `You turn the knob: alpha = ${f.a}. ${first ? 'Nothing is learned yet, so all weights are 0.' : 'The old weights are thrown away and learned again.'}`, vars: { 'alpha (set)': f.a }, panels: [curve(new Array(deg + 1).fill(0)), bars(new Array(deg + 1).fill(0)), errs()] }))
      runs.push(f)
      const size = Math.max(...f.w.slice(1).map(Math.abs)), e3 = errs()
      rec.f(() => ({ line: 3, note: `fit() finds ${f.w.length} parameters by itself; the largest weight is ${fmt(size, 2)}. Training MSE ${fmt(f.tr)}, validation MSE ${fmt(f.va)}.`, vars: { 'alpha (set)': f.a, 'largest weight (learned)': fmt(size, 2), 'validation MSE': fmt(f.va) }, row: [f.a, fmt(size, 2), fmt(f.tr), fmt(f.va)], panels: [curve(f.w), bars(f.w), e3] }))
    }
    const b = runs.reduce((m, q, i) => (q.va < runs[m].va ? i : m), 0), best = runs[b]
    rec.f(() => ({ line: 5, note: `alpha = ${best.a} has the lowest validation error (${fmt(best.va)}). You chose the knob; the data chose the weights. Report the result on separate test rows.`, vars: { 'best alpha': best.a, 'validation MSE': fmt(best.va) }, panels: [curve(best.w), bars(best.w), errs(b)] }))
    return { headline: `Best alpha ${best.a}: validation MSE ${fmt(best.va)}`, metrics: { 'best alpha': best.a, 'validation MSE': fmt(best.va) }, columns: ['alpha', 'largest weight', 'training MSE', 'validation MSE'] }
  },
  complexity: { time: 'O(settings · cost(fit))', space: 'O(degree)', note: 'Every value of a hyperparameter costs a full training run.', model: n => n, sizes: [1000, 2000, 4000, 8000], gen: (n, s) => wave(n, s) },
}

// ============ Experiment log ============
/** A short fingerprint of the data (32-bit FNV-1a), so a log can say exactly which rows were used. */
export function fingerprint(rows: unknown) {
  let h = 0x811c9dc5
  for (const c of JSON.stringify(rows)) { h ^= c.charCodeAt(0); h = Math.imul(h, 0x01000193) }
  return (h >>> 0).toString(16).padStart(8, '0').slice(0, 6)
}
/** One experiment: split with the seed, vote with k neighbours, score the held-out rows. */
export function trackedRun(pts: Pt[], k: number, seed: number) {
  const { fresh, known } = heldOut(pts.length, 0.3, seed), T = known.map(i => pts[i])
  return mean(fresh.map(i => (knnPredict(T, pts[i].x, pts[i].y, k) === pts[i].label ? 1 : 0)))
}
export const tracking: Algo = {
  id: 'tracking',
  name: 'Experiment log: record a run, then repeat it',
  topics: ['M075'],
  data: 'none',
  params: [{ key: 'noise', label: 'Noise in the data', type: 'range', min: 0.1, max: 0.6, step: 0.05, default: 0.4 }, { key: 'seed', label: 'Data seed', type: 'range', min: 1, max: 99, step: 1, default: 4 }],
  presets: [{ id: 'k', name: 'KNN on two moons, three settings', make: () => null }],
  code: [
    'data = load(); version = sha(data)       # which rows?',
    'for k in [1, 5, 15]:                     # which settings?',
    '    score = run(data, k, seed)           # which random split?',
    '    log(version, k, seed, score)         # e.g. mlflow.log_params, log_metric',
    'best = max(log, key=score)',
    'run(data, best.k, best.seed)             # same record, same number',
    'run(data, best.k)                        # seed not recorded',
    'run(new_data, best.k, best.seed)         # data version changed',
  ],
  run(_d, p, rec) {
    const v1 = moons(60, +p.seed, +p.noise), v2 = [...v1, ...moons(20, +p.seed + 50, +p.noise)], id1 = fingerprint(v1), id2 = fingerprint(v2)
    const pct = (v: number) => `${fmt(100 * v, 1)}%`, log: (string | number)[][] = []
    const table = (hiRows: number[] = [], hiCells: XY[] = []): TablePanel => ({ kind: 'table', title: 'Experiment log', columns: ['run', 'data', 'k', 'seed', 'score'], rows: log.map(r => r.slice()), hiRows, hiCells })
    rec.f(() => ({ line: 1, note: `${v1.length} rows, fingerprint ${id1}. If one value in the data changes, the fingerprint changes too.`, vars: { rows: v1.length, version: id1 }, panels: [{ kind: 'plane', x: extent(v1).x, y: extent(v1).y, legend: classLegend(2), points: pts2scene(v1) }] }))
    const runs = [1, 5, 15].map(k => ({ k, seed: 42, score: trackedRun(v1, k, 42) }))
    runs.forEach((r, i) => { log.push([i + 1, id1, r.k, r.seed, pct(r.score)]); const t = table([i]); rec.f(() => ({ line: 4, note: `Run ${i + 1}: k = ${r.k} scores ${pct(r.score)} on the held-out rows. Data, setting, seed and score go into the log together.`, vars: { k: r.k, seed: r.seed, score: pct(r.score) }, row: [i + 1, id1, r.k, r.seed, pct(r.score)], panels: [t] })) })
    const best = runs.reduce((a, b) => (b.score > a.score ? b : a)), at = runs.indexOf(best), tb = table([at])
    rec.f(() => ({ line: 5, note: `Run ${at + 1} looks best. One seed is one draw of luck, so compare several before you claim a win.`, vars: { best: `run ${at + 1}`, score: pct(best.score) }, panels: [tb] }))
    const again = trackedRun(v1, best.k, best.seed)
    log.push(['repeat', id1, best.k, best.seed, pct(again)])
    const t1 = table([at, 3])
    rec.f(() => ({ line: 6, note: `Repeat from the record: same data, same k, same seed. The score is ${pct(again)} again, exactly.`, vars: { recorded: pct(best.score), repeated: pct(again) }, row: ['repeat', id1, best.k, best.seed, pct(again)], panels: [t1] }))
    const others = [7, 19, 88].map(seed => trackedRun(v1, best.k, seed)), lo = Math.min(...others), hi = Math.max(...others)
    log.push(['no seed', id1, best.k, '?', lo === hi ? pct(lo) : `${pct(lo)} to ${pct(hi)}`])
    const t2 = table([4], [[4, 3]])
    rec.f(() => ({ line: 7, note: `Seed not written down: three other splits give ${others.map(pct).join(', ')}. Nobody can tell which one you had.`, vars: { recorded: pct(best.score), 'other seeds': others.map(pct).join(', ') }, row: ['no seed', id1, best.k, '?', `${pct(lo)} to ${pct(hi)}`], panels: [t2] }))
    const moved = trackedRun(v2, best.k, best.seed)
    log.push(['new data', id2, best.k, best.seed, pct(moved)])
    const t3 = table([5], [[5, 1]])
    rec.f(() => ({ line: 8, note: `Someone added ${v2.length - v1.length} rows. The score is now ${pct(moved)}, and only the fingerprint (${id1} → ${id2}) explains why this is a different experiment.`, vars: { version: id2, rows: v2.length, score: pct(moved) }, row: ['new data', id2, best.k, best.seed, pct(moved)], panels: [t3] }))
    return { headline: `Same record, same score: ${pct(best.score)} and ${pct(again)}`, metrics: { recorded: pct(best.score), repeated: pct(again), 'data version': id1 }, columns: ['run', 'data', 'k', 'seed', 'score'] }
  },
  complexity: { time: 'O(runs · cost(fit))', space: 'one line per run', note: 'Writing the log costs nothing next to training.', model: n => n, sizes: [], gen: () => null },
}
