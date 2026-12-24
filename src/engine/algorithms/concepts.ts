// Visualisers for the "think before you model" topics: framing, data collection, missingness, features, pipelines.
import { moons } from '../datasets'
import { extent, lstsq, mean, median, r2score, range, rng, sigmoid, std } from '../math'
import { logisticFit, logisticProba } from '../models'
import { classLegend, fmt } from '../scene'
import type { Algo, PlanePanel, TablePanel, XY } from '../types'

// ============ The five learning paradigms ============
export const paradigms: Algo = {
  id: 'paradigms',
  name: 'Same data, five kinds of feedback',
  topics: ['M002'],
  data: 'none',
  params: [{ key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 5 }],
  presets: [{ id: 'm', name: 'Two moons', make: () => null }],
  code: [
    'supervised:       every x comes with its answer y',
    'unsupervised:     only x, no answers',
    'semi-supervised:  a few answers, many plain x',
    'self-supervised:  hide part of x and predict it',
    'reinforcement:    act, then receive a reward',
  ],
  run(_d, p, rec) {
    const pts = moons(60, +p.seed, 0.09), e = extent(pts), g = rng(+p.seed + 9)
    const plane = (points: PlanePanel['points'], extra: Partial<PlanePanel> = {}): PlanePanel => ({ kind: 'plane', x: e.x, y: e.y, points, ...extra })
    rec.f(() => ({ line: 1, note: 'Supervised: every point has a label (colour and shape). The model learns the link from position to label.', row: ['supervised', 'a label for every row', 'spam or not, price'], panels: [plane(pts.map(q => ({ x: q.x, y: q.y, c: q.label })), { legend: classLegend(2) })] }))
    rec.f(() => ({ line: 2, note: 'Unsupervised: the same points without labels. You can still see two curved groups, and finding them is the task.', row: ['unsupervised', 'nothing', 'customer groups'], panels: [plane(pts.map(q => ({ x: q.x, y: q.y, c: -1, tone: 'muted' })))] }))
    const known = new Set([...[0, 1].flatMap(c => g.shuffle(range(60).filter(i => pts[i].label === c)).slice(0, 3))])
    rec.f(() => ({ line: 3, note: 'Semi-supervised: 6 labels for 60 points. The shape of the unlabelled points shows how far each label should spread.', row: ['semi-supervised', 'a few labels', 'medical scans'], panels: [plane(pts.map((q, i) => ({ x: q.x, y: q.y, c: known.has(i) ? q.label : -1, r: known.has(i) ? 7 : 4, o: known.has(i) ? 1 : 0.45 })))] }))
    const hidden = new Set(g.shuffle(range(60)).slice(0, 14))
    rec.f(() => ({ line: 4, note: 'Self-supervised: hide the y-coordinate of some points (dashed lines) and predict it from x. The data makes its own answers.', row: ['self-supervised', 'answers cut from x itself', 'next-word prediction'], panels: [plane(pts.map((q, i) => ({ x: q.x, y: q.y, c: -1, tone: hidden.has(i) ? 'accent' : 'c0', o: hidden.has(i) ? 0.35 : 1 })), { lines: range(60).filter(i => hidden.has(i)).map(i => ({ x1: pts[i].x, y1: e.y[0], x2: pts[i].x, y2: e.y[1], tone: 'accent', dash: true, w: 1, o: 0.7 })) })] }))
    const path: XY[] = [[-1.8, -0.6], [-1, -0.9], [0, -0.7], [1, -0.4], [2, 0.2], [2.6, 0.9]]
    rec.f(() => ({ line: 5, note: 'Reinforcement: no dataset at all. An agent moves, gets +1 at the goal, and learns which moves led there.', row: ['reinforcement', 'a reward after acting', 'games, robots'], panels: [{ kind: 'plane', x: [-3, 4], y: [-2, 2], arrows: path.slice(1).map((q, i) => ({ x1: path[i][0], y1: path[i][1], x2: q[0], y2: q[1] })), points: [{ x: path[0][0], y: path[0][1], tone: 'c0', r: 8, label: 'agent' }, { x: 2.6, y: 0.9, tone: 'good', r: 9, label: 'goal +1' }, { x: 0.8, y: 0.8, tone: 'bad', r: 8, label: 'trap −1' }] }] }))
    return { headline: 'The kind of feedback you have decides the paradigm', columns: ['paradigm', 'feedback', 'example'] }
  },
  complexity: { time: 'concept only', space: 'concept only', note: 'Nothing to compute here.', model: n => n, sizes: [], gen: () => null },
}

// ============ X, y and shapes ============
export const shapes: Algo = {
  id: 'shapes',
  name: 'Rows, columns and shapes',
  topics: ['M009'],
  data: 'none',
  params: [{ key: 'row', label: 'Sample to look at', type: 'range', min: 0, max: 4, step: 1, default: 1 }, { key: 'col', label: 'Feature to look at', type: 'range', min: 0, max: 2, step: 1, default: 0 }],
  presets: [{ id: 's', name: 'Five students', make: () => null }],
  code: [
    'df                         # the whole table',
    "X = df[['hours', 'attendance', 'sleep']]      # features: 2-D",
    "y = df['marks']                               # label: 1-D",
    'X.iloc[i]                  # one sample  = one row',
    "X['hours']                 # one feature = one column",
    'model.predict(X.iloc[[i]]) # one sample must stay 2-D: shape (1, 3)',
  ],
  run(_d, p, rec) {
    const names = ['hours', 'attendance', 'sleep'], X = [[2, 65, 7], [5, 90, 6], [1, 50, 8], [7, 95, 7], [4, 80, 5]], y = [48, 78, 35, 91, 66]
    const i = +p.row, j = +p.col
    const t = (hi: Partial<TablePanel>, title: string): TablePanel => ({ kind: 'table', title, columns: ['', ...names, 'marks'], rows: X.map((r, k) => [`student ${k}`, ...r, y[k]]), ...hi })
    rec.f(() => ({ line: 1, note: 'A dataset is a table: 5 rows and 4 columns.', vars: { 'df.shape': '(5, 4)' }, row: ['df', '(5, 4)', 'table'], panels: [t({}, 'df')] }))
    rec.f(() => ({ line: 2, note: 'X holds the inputs. Its shape is (n_samples, n_features) = (5, 3).', vars: { 'X.shape': '(5, 3)' }, row: ['X', '(5, 3)', '2-D'], panels: [t({ hiCells: X.flatMap((r, a) => r.map((_, b) => [a, b + 1] as XY)) }, 'X: the features')] }))
    rec.f(() => ({ line: 3, note: 'y holds the answer for each row. It is one number per sample, so its shape is (5,).', vars: { 'y.shape': '(5,)' }, row: ['y', '(5,)', '1-D'], panels: [t({ hiCells: range(5).map(a => [a, 4] as XY) }, 'y: the labels')] }))
    rec.f(() => ({ line: 4, note: `Sample ${i} is one row: ${names.map((n, k) => `${n} = ${X[i][k]}`).join(', ')}.`, vars: { [`X.iloc[${i}]`]: `[${X[i].join(', ')}]`, shape: '(3,)' }, row: [`X.iloc[${i}]`, '(3,)', '1-D'], panels: [t({ hiRows: [i] }, 'One sample')] }))
    rec.f(() => ({ line: 5, note: `Feature "${names[j]}" is one column: the same measurement for every student.`, vars: { [names[j]]: `[${X.map(r => r[j]).join(', ')}]`, shape: '(5,)' }, row: [`X['${names[j]}']`, '(5,)', '1-D'], panels: [t({ hiCells: range(5).map(a => [a, j + 1] as XY) }, 'One feature')] }))
    rec.f(() => ({ line: 6, note: 'To predict for one student, keep the double brackets so the shape is (1, 3). A flat (3,) array raises "Expected 2D array, got 1D array instead".', vars: { [`X.iloc[[${i}]].shape`]: '(1, 3)' }, row: [`X.iloc[[${i}]]`, '(1, 3)', '2-D'], panels: [{ kind: 'table', title: `X.iloc[[${i}]]`, columns: ['', ...names], rows: [[`student ${i}`, ...X[i]]], hiRows: [0] }] }))
    return { headline: 'X is (samples, features); y is (samples,)', columns: ['object', 'shape', 'kind'] }
  },
  complexity: { time: 'O(1) to slice', space: 'O(n · d)', note: 'A table of n rows and d columns stores n · d numbers.', model: n => n, sizes: [], gen: () => null },
}

// ============ Problem framing: metric and cost ============
export function framingData(seed: number) {
  const g = rng(seed)
  return range(400).map(() => { const p = sigmoid(-1.6 + g.normal() * 1.4); return { p, y: g.next() < p ? 1 : 0 } })
}
export const framing: Algo = {
  id: 'framing',
  name: 'The cost of errors decides the best model',
  topics: ['M013'],
  data: 'none',
  params: [
    { key: 'fn', label: 'Cost of missing a failing student', type: 'range', min: 1, max: 20, step: 1, default: 10 },
    { key: 'fp', label: 'Cost of a needless alert', type: 'range', min: 1, max: 20, step: 1, default: 1 },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 2 },
  ],
  presets: [{ id: 's', name: '400 students, who will fail?', make: () => null }],
  code: [
    'y = 1 if the student fails the next test        # exact target',
    'baseline: predict "nobody fails"',
    'for t in thresholds:',
    '    alert = P(fail) >= t',
    '    cost[t] = c_FN * missed + c_FP * needless alerts',
    'best t = argmin cost                    # theory: c_FP / (c_FP + c_FN)',
  ],
  run(_d, p, rec) {
    const D = framingData(+p.seed), n = D.length, cn = +p.fn, cp = +p.fp, pos = D.filter(q => q.y).length
    const at = (t: number) => { let FN = 0, FP = 0; for (const q of D) { if (q.y && q.p < t) FN++; if (!q.y && q.p >= t) FP++ } return { FN, FP, cost: (100 * (cn * FN + cp * FP)) / n, acc: 1 - (FN + FP) / n } }
    const base = { cost: (100 * cn * pos) / n, acc: 1 - pos / n }
    rec.f(() => ({ line: 1, note: `Target: "fails the next test". ${pos} of ${n} students do (${fmt((100 * pos) / n, 1)}%).`, vars: { students: n, failing: pos }, panels: [{ kind: 'bars', title: 'Outcomes', items: [{ label: 'pass', value: n - pos, tone: 'c0' }, { label: 'fail', value: pos, tone: 'c1' }] }] }))
    rec.f(() => ({ line: 2, note: `A model that never raises an alert is already ${fmt(base.acc * 100, 1)}% accurate, yet it helps nobody. Its cost is ${fmt(base.cost, 1)} per 100 students.`, vars: { accuracy: `${fmt(base.acc * 100, 1)}%`, cost: fmt(base.cost, 1) }, row: ['never alert', '-', `${fmt(base.acc * 100, 1)}%`, fmt(base.cost, 1)], panels: [] }))
    const ts = range(19).map(i => (i + 1) / 20), C: XY[] = [], A: XY[] = []
    const yMax = Math.max(base.cost, ...ts.map(t => at(t).cost)) * 1.1
    const view = (): PlanePanel[] => [
      { kind: 'plane', title: 'Cost per 100 students', x: [0, 1], y: [0, yMax], xLabel: 'threshold', yLabel: 'cost', lines: [{ x1: 0, y1: base.cost, x2: 1, y2: base.cost, tone: 'muted', dash: true }], paths: [{ pts: C.slice(), tone: 'accent', w: 2.5 }], points: C.slice(-1).map(([x, y]) => ({ x, y, tone: 'accent' })), legend: [{ tone: 'accent', label: 'model' }, { tone: 'muted', label: 'never alert' }] },
      { kind: 'plane', title: 'Accuracy', x: [0, 1], y: [0, 1], xLabel: 'threshold', yLabel: 'accuracy', lines: [{ x1: 0, y1: base.acc, x2: 1, y2: base.acc, tone: 'muted', dash: true }], paths: [{ pts: A.slice(), tone: 'c0', w: 2.5 }] },
    ]
    ts.forEach(t => { const s = at(t); C.push([t, s.cost]); A.push([t, s.acc]); const v = view(); rec.f(() => ({ line: 5, note: `Alert when P(fail) ≥ ${fmt(t, 2)}: ${s.FN} missed, ${s.FP} needless alerts, cost ${fmt(s.cost, 1)}.`, vars: { t: fmt(t, 2), missed: s.FN, needless: s.FP, cost: fmt(s.cost, 1) }, row: [fmt(t, 2), `${s.FN} / ${s.FP}`, `${fmt(s.acc * 100, 1)}%`, fmt(s.cost, 1)], panels: v })) })
    const best = C.reduce((a, b) => (b[1] < a[1] ? b : a)), bestA = A.reduce((a, b) => (b[1] > a[1] ? b : a)), theory = cp / (cp + cn)
    rec.f(() => ({ line: 6, note: `Lowest cost at threshold ${fmt(best[0], 2)} (theory for calibrated probabilities: ${fmt(theory, 2)}). Accuracy alone would pick ${fmt(bestA[0], 2)}. The problem definition, not the algorithm, made that choice.`, vars: { 'best for cost': fmt(best[0], 2), 'best for accuracy': fmt(bestA[0], 2), theory: fmt(theory, 3) }, panels: view() }))
    return { headline: `Best threshold ${fmt(best[0], 2)} for cost, ${fmt(bestA[0], 2)} for accuracy`, metrics: { 'cost at best': fmt(best[1], 1), 'cost of doing nothing': fmt(base.cost, 1), 'theory threshold': fmt(theory, 3) }, columns: ['threshold', 'missed / needless', 'accuracy', 'cost'] }
  },
  complexity: { time: 'O(n · thresholds)', space: 'O(n)', note: 'Scoring every threshold on the validation rows.', model: n => n, sizes: [], gen: () => null },
}

// ============ Sampling bias ============
export const sampling: Algo = {
  id: 'sampling',
  name: 'Sampling bias: more data does not fix it',
  topics: ['M014'],
  data: 'none',
  params: [
    { key: 'where', label: 'Where you ask', type: 'select', default: 'library', options: [{ value: 'random', label: 'Random students (fair)' }, { value: 'library', label: 'Only at the library (biased)' }, { value: 'fixed', label: 'Library, then reweighted' }] },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 3 },
  ],
  presets: [{ id: 'c', name: 'Study hours in a college', make: () => null }],
  code: [
    'population: 30% keen students (4 h/day), 70% casual (1.5 h/day)',
    'for n in 10, 20, 50, ..., 5000:',
    '    sample = ask n students at the chosen place',
    '    estimate = mean(sample);  margin = 1.96 * std / sqrt(n)',
    'compare the estimate with the true mean',
  ],
  run(_d, p, rec) {
    const g = rng(+p.seed), share = 0.3, mu = [1.5, 4], truth = share * mu[1] + (1 - share) * mu[0], pKeen = p.where === 'random' ? share : 0.8
    rec.f(() => ({ line: 1, note: `The true average is 0.3 × 4 + 0.7 × 1.5 = ${fmt(truth, 2)} hours. ${p.where === 'random' ? 'You ask students at random.' : 'At the library, 80% of the people you meet are keen students.'}`, vars: { 'true mean': fmt(truth, 2), 'keen in sample': `${pKeen * 100}%` }, panels: [{ kind: 'bars', title: 'Share of keen students', domain: [0, 1], items: [{ label: 'college', value: share, tone: 'c0' }, { label: 'your sample', value: pKeen, tone: 'c1' }] }] }))
    const ns = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000], out: { n: number; m: number; se: number }[] = []
    for (const n of ns) {
      const S = range(n).map(() => { const k = g.next() < pKeen ? 1 : 0; return { k, h: mu[k] + g.normal() * 0.8 } })
      const w = S.map(s => (p.where === 'fixed' ? (s.k ? share / pKeen : (1 - share) / (1 - pKeen)) : 1)), W = w.reduce((a, b) => a + b, 0)
      const m = S.reduce((a, s, i) => a + w[i] * s.h, 0) / W, se = Math.sqrt(S.reduce((a, s, i) => a + (w[i] * (s.h - m)) ** 2, 0)) / W
      out.push({ n, m, se })
      const o = out.slice(), inside = Math.abs(m - truth) <= 1.96 * se
      rec.f(() => ({ line: 4, note: `n = ${n}: estimate ${fmt(m, 2)} ± ${fmt(1.96 * se, 2)}. ${inside ? 'The margin contains the truth.' : 'The margin misses the truth.'}`, vars: { n, estimate: fmt(m, 2), margin: fmt(1.96 * se, 2) }, row: [n, fmt(m, 2), `± ${fmt(1.96 * se, 2)}`, inside ? 'yes' : 'no'], panels: [{ kind: 'plane', title: 'Estimate and 95% margin against sample size', x: [0.8, 3.9], y: [0.5, 5], xLabel: 'log10(sample size)', yLabel: 'hours per day', legend: [{ tone: 'good', label: 'true mean' }, { tone: 'accent', label: 'estimate' }], lines: [{ x1: 0.8, y1: truth, x2: 3.9, y2: truth, tone: 'good', dash: true, w: 2 }, ...o.map(q => ({ x1: Math.log10(q.n), y1: q.m - 1.96 * q.se, x2: Math.log10(q.n), y2: q.m + 1.96 * q.se, tone: 'accent' as const, w: 2 }))], points: o.map(q => ({ x: Math.log10(q.n), y: q.m, tone: 'accent', r: 5 })) }] }))
    }
    const last = out[out.length - 1]
    rec.f(() => ({ line: 5, note: p.where === 'random' ? 'Random sampling closes in on the truth as n grows.' : p.where === 'library' ? 'The margin shrinks around the wrong number. More of the same biased data only makes you more confident in the mistake.' : 'Weighting each group by its real share repairs the estimate, but only because you know that share and met both groups.', panels: [] }))
    return { headline: `With n = 5000 the estimate is ${fmt(last.m, 2)}; the truth is ${fmt(truth, 2)}`, metrics: { estimate: fmt(last.m, 2), truth: fmt(truth, 2), error: fmt(last.m - truth, 2) }, columns: ['n', 'estimate', 'margin', 'contains truth'] }
  },
  complexity: { time: 'O(n)', space: 'O(1)', note: 'The margin shrinks like 1/√n; the bias does not shrink at all.', model: n => n, sizes: [], gen: () => null },
}

// ============ MCAR, MAR, MNAR ============
export function missingData(seed: number, kind: string) {
  const g = rng(seed)
  return range(200).map(() => {
    const age = 20 + g.next() * 40, income = 10 + 0.9 * age + g.normal() * 7
    const pr = kind === 'mcar' ? 0.4 : kind === 'mar' ? sigmoid((age - 42) / 4) : sigmoid((income - 48) / 5)
    return { age, income, miss: g.next() < pr }
  })
}
export const mechanisms: Algo = {
  id: 'mechanisms',
  name: 'Why values go missing: MCAR, MAR, MNAR',
  topics: ['M016'],
  data: 'none',
  params: [{ key: 'kind', label: 'Mechanism', type: 'select', default: 'mar', options: [{ value: 'mcar', label: 'MCAR: pure chance' }, { value: 'mar', label: 'MAR: depends on age (seen)' }, { value: 'mnar', label: 'MNAR: depends on income itself' }] }, { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 4 }],
  presets: [{ id: 's', name: 'Survey: age and income', make: () => null }],
  code: [
    'income goes missing with a probability that depends on ...',
    '    MCAR: nothing | MAR: age | MNAR: the income itself',
    'drop:   mean(income where observed)',
    'impute: fit income ~ age on observed rows, fill the gaps',
    'compare both with the true mean',
  ],
  run(_d, p, rec) {
    const D = missingData(+p.seed, String(p.kind)), obs = D.filter(d => !d.miss), truth = mean(D.map(d => d.income)), drop = mean(obs.map(d => d.income))
    const e = extent(D.map(d => ({ x: d.age, y: d.income })))
    const [b, w] = lstsq(obs.map(d => [1, d.age]), obs.map(d => d.income)), fill = (a: number) => b + w * a
    const imp = mean(D.map(d => (d.miss ? fill(d.age) : d.income)))
    const base = (extra: Partial<PlanePanel> = {}, hide = true): PlanePanel => ({ kind: 'plane', x: e.x, y: e.y, xLabel: 'age', yLabel: 'income', legend: [{ tone: 'c0', label: 'observed' }, { tone: 'bad', label: 'missing (true value)' }], points: D.map(d => ({ x: d.age, y: d.income, tone: d.miss ? 'bad' : 'c0', o: d.miss ? (hide ? 0.45 : 1) : 1, r: 3.5 })), ...extra })
    const why = p.kind === 'mcar' ? 'The red points are scattered everywhere: chance alone removed them.' : p.kind === 'mar' ? 'The red points sit on the right: older people skipped the question, and you can see their age.' : 'The red points sit at the top: high earners hid their income, and nothing you recorded tells you so.'
    rec.f(() => ({ line: 1, note: `200 people. The true mean income is ${fmt(truth, 2)}.`, vars: { 'true mean': fmt(truth, 2) }, row: ['truth', fmt(truth, 2), '-'], panels: [{ ...base(), legend: undefined, points: D.map(d => ({ x: d.age, y: d.income, tone: 'c0', r: 3.5 })) }] }))
    rec.f(() => ({ line: 2, note: `${D.length - obs.length} incomes go missing. ${why}`, vars: { missing: D.length - obs.length }, panels: [base()] }))
    rec.f(() => ({ line: 3, note: `Dropping the gaps gives ${fmt(drop, 2)}, off by ${fmt(drop - truth, 2)}.`, vars: { 'mean after dropping': fmt(drop, 2) }, row: ['drop rows', fmt(drop, 2), fmt(drop - truth, 2)], panels: [base({ lines: [{ x1: e.x[0], y1: truth, x2: e.x[1], y2: truth, tone: 'good', dash: true, w: 2 }, { x1: e.x[0], y1: drop, x2: e.x[1], y2: drop, tone: 'accent', w: 2 }] })] }))
    rec.f(() => ({ line: 4, note: `Fill each gap from age with the line income = ${fmt(w, 2)} × age + ${fmt(b, 2)}. The mean becomes ${fmt(imp, 2)}, off by ${fmt(imp - truth, 2)}.`, vars: { slope: fmt(w, 2), 'mean after imputing': fmt(imp, 2) }, row: ['impute from age', fmt(imp, 2), fmt(imp - truth, 2)], panels: [{ ...base({ lines: [{ x1: e.x[0], y1: fill(e.x[0]), x2: e.x[1], y2: fill(e.x[1]), tone: 'accent', w: 2.5 }] }), legend: [{ tone: 'c0', label: 'observed' }, { tone: 'accent', label: 'filled from age' }], points: D.map(d => ({ x: d.age, y: d.miss ? fill(d.age) : d.income, tone: d.miss ? 'accent' : 'c0', r: 3.5 })) }] }))
    rec.f(() => ({ line: 5, note: p.kind === 'mcar' ? 'MCAR: dropping rows loses data but adds no systematic error.' : p.kind === 'mar' ? 'MAR: dropping rows is biased, and using the column that explains the gaps repairs most of it.' : 'MNAR: imputing from age helps only a little, because the reason for the gap is the value you cannot see.', panels: [{ kind: 'bars', title: 'Mean income', items: [{ label: 'truth', value: truth, tone: 'good' }, { label: 'drop rows', value: drop, tone: 'bad' }, { label: 'impute', value: imp, tone: 'accent' }] }] }))
    return { headline: `Error after dropping ${fmt(drop - truth, 2)}, after imputing ${fmt(imp - truth, 2)}`, metrics: { truth: fmt(truth, 2), drop: fmt(drop, 2), impute: fmt(imp, 2) }, columns: ['method', 'mean income', 'error'] }
  },
  complexity: { time: 'O(n)', space: 'O(n)', note: 'One regression on the observed rows.', model: n => n, sizes: [], gen: () => null },
}

// ============ Feature engineering ============
export function hourData(seed: number) {
  const g = rng(seed)
  return range(168).map(i => { const hour = i % 24, weekend = Math.floor(i / 24) >= 5 ? 1 : 0; return { hour, weekend, y: 40 + 22 * Math.cos((2 * Math.PI * (hour - 19)) / 24) + 12 * weekend + g.normal() * 5 } })
}
export const feateng: Algo = {
  id: 'feateng',
  name: 'Feature engineering: the clock is a circle',
  topics: ['M021'],
  data: 'none',
  params: [{ key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 6 }],
  presets: [{ id: 'h', name: 'Food orders per hour, one week', make: () => null }],
  code: [
    "A: X = df[['hour']]                            # raw number 0..23",
    "B: sin = np.sin(2*np.pi*hour/24); cos = np.cos(2*np.pi*hour/24)",
    "C: B + is_weekend                              # from the date",
    'same model each time: LinearRegression().fit(X, y)',
  ],
  run(_d, p, rec) {
    const D = hourData(+p.seed), y = D.map(d => d.y), a = (h: number) => (2 * Math.PI * h) / 24
    const sets: { name: string; f: (h: number, w: number) => number[]; note: string; line: number }[] = [
      { name: 'raw hour', f: h => [1, h], line: 1, note: 'A straight line in "hour" cannot rise and fall, and it treats 23:00 and 00:00 as far apart.' },
      { name: 'sin + cos', f: h => [1, Math.sin(a(h)), Math.cos(a(h))], line: 2, note: 'Two new columns place each hour on a circle, so 23:00 sits next to 00:00. The linear model can now draw a wave.' },
      { name: '+ weekend', f: (h, w) => [1, Math.sin(a(h)), Math.cos(a(h)), w], line: 3, note: 'One more column read from the date lifts Saturday and Sunday.' },
    ]
    const yr = extent(D.map(d => ({ x: d.hour, y: d.y }))).y, bars: { label: string; value: number }[] = []
    rec.f(() => ({ line: 1, note: '168 hours of orders. Pink squares are weekend hours. Demand peaks in the evening and wraps around midnight.', panels: [{ kind: 'plane', x: [-0.5, 23.5], y: yr, xLabel: 'hour of day', yLabel: 'orders', legend: classLegend(2, ['weekday', 'weekend']), points: D.map(d => ({ x: d.hour, y: d.y, c: d.weekend, r: 3.5 })) }] }))
    for (const s of sets) {
      const X = D.map(d => s.f(d.hour, d.weekend)), w = lstsq(X, y), pred = X.map(x => x.reduce((t, v, j) => t + v * w[j], 0)), r2 = r2score(y, pred)
      bars.push({ label: s.name, value: r2 })
      const line = (wk: number) => range(95).map(i => { const h = i / 4; return [h, s.f(h, wk).reduce((t, v, j) => t + v * w[j], 0)] as XY }), bs = bars.slice()
      rec.f(() => ({ line: s.line, note: `${s.note} R² = ${fmt(r2)}.`, vars: { features: s.f(0, 0).length - 1, R2: fmt(r2) }, row: [s.name, s.f(0, 0).length - 1, fmt(r2)], panels: [{ kind: 'plane', x: [-0.5, 23.5], y: yr, xLabel: 'hour of day', yLabel: 'orders', legend: classLegend(2, ['weekday', 'weekend']), paths: [{ pts: line(0), tone: 'accent', w: 2.5 }, ...(s.line === 3 ? [{ pts: line(1), tone: 'accent' as const, w: 2.5, dash: true }] : [])], points: D.map(d => ({ x: d.hour, y: d.y, c: d.weekend, r: 3, o: 0.75 })) }, { kind: 'bars', title: 'R² of the same linear model', domain: [0, 1], items: bs.map((b, k) => ({ ...b, tone: k === bs.length - 1 ? 'accent' : 'c0' })) }] }))
    }
    rec.f(() => ({ line: 4, note: 'The model never changed. Only the columns did, and that was enough.', panels: [] }))
    return { headline: `R² ${bars.map(b => fmt(b.value, 2)).join(' → ')} with the same model`, metrics: Object.fromEntries(bars.map(b => [b.label, fmt(b.value)])), columns: ['features', 'columns', 'R²'] }
  },
  complexity: { time: 'O(n) per new column', space: 'O(n) per new column', note: 'Making features is cheap; thinking of them is the work.', model: n => n, sizes: [], gen: () => null },
}

// ============ Pipeline ============
export const PIPE = {
  X: [[2, 60], [null, 85], [1, 50], [6, 92], [3, null], [7, 88], [4, 70], [null, 95]] as (number | null)[][],
  y: [0, 1, 0, 1, 0, 1, 1, 1],
}
export const pipeline: Algo = {
  id: 'pipeline',
  name: 'Pipeline: impute, scale, classify',
  topics: ['M056'],
  data: 'none',
  params: [{ key: 'hours', label: 'New student: hours (0 = missing)', type: 'range', min: 0, max: 8, step: 0.5, default: 0 }, { key: 'att', label: 'New student: attendance', type: 'range', min: 40, max: 100, step: 1, default: 72 }],
  presets: [{ id: 's', name: 'Eight students, some gaps', make: () => null }],
  code: [
    "pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression())",
    'pipe.fit(X_train, y_train)',
    '    step 1  median per column, fill the gaps',
    '    step 2  mean and std per column, rescale',
    '    step 3  fit the weights',
    'pipe.predict_proba(X_new)      # same medians, means, stds and weights; nothing is re-learned',
  ],
  run(_d, p, rec) {
    const names = ['hours', 'attendance'], X = PIPE.X, y = PIPE.y
    const tbl = (rows: (number | null)[][], title: string, hi: XY[] = []): TablePanel => ({ kind: 'table', title, columns: ['', ...names, 'passed'], rows: rows.map((r, i) => [`student ${i}`, ...r.map(v => (v === null ? 'NaN' : +fmt(v, 2))), y[i]]), hiCells: hi })
    const gaps = X.flatMap((r, i) => r.map((v, j) => (v === null ? [i, j + 1] as XY : null))).filter((v): v is XY => !!v)
    rec.f(() => ({ line: 1, note: 'Three steps chained into one object. The highlighted cells are missing.', panels: [tbl(X, 'X_train, y_train', gaps)] }))
    const med = names.map((_, j) => median(X.map(r => r[j]).filter((v): v is number => v !== null)))
    const A = X.map(r => r.map((v, j) => v ?? med[j]))
    rec.f(() => ({ line: 3, note: `Medians of the training rows: hours ${fmt(med[0], 2)}, attendance ${fmt(med[1], 2)}. They fill the gaps.`, vars: { 'median hours': fmt(med[0], 2), 'median attendance': fmt(med[1], 2) }, row: ['imputer', fmt(med[0], 2), fmt(med[1], 2)], panels: [tbl(A, 'After imputing', gaps)] }))
    const mu = names.map((_, j) => mean(A.map(r => r[j]))), sd = names.map((_, j) => std(A.map(r => r[j])))
    const Z = A.map(r => r.map((v, j) => (v - mu[j]) / sd[j]))
    rec.f(() => ({ line: 4, note: `Means ${fmt(mu[0], 2)} and ${fmt(mu[1], 2)}, standard deviations ${fmt(sd[0], 2)} and ${fmt(sd[1], 2)}. Every column now has mean 0 and std 1.`, vars: { mean: `${fmt(mu[0], 2)}, ${fmt(mu[1], 2)}`, std: `${fmt(sd[0], 2)}, ${fmt(sd[1], 2)}` }, row: ['scaler', `${fmt(mu[0], 2)} ± ${fmt(sd[0], 2)}`, `${fmt(mu[1], 2)} ± ${fmt(sd[1], 2)}`], panels: [tbl(Z, 'After scaling')] }))
    const w = logisticFit(Z, y)
    rec.f(() => ({ line: 5, note: `Logistic regression learns weights ${fmt(w[1])} and ${fmt(w[2])} with bias ${fmt(w[0])}.`, vars: { 'w hours': fmt(w[1]), 'w attendance': fmt(w[2]), bias: fmt(w[0]) }, row: ['classifier', fmt(w[1]), fmt(w[2])], panels: [{ kind: 'bars', title: 'Learned weights', items: [{ label: 'hours', value: w[1], tone: 'c0' }, { label: 'attendance', value: w[2], tone: 'c1' }, { label: 'bias', value: w[0], tone: 'muted' }] }] }))
    const raw = [+p.hours || null, +p.att], f1 = raw.map((v, j) => v ?? med[j]), f2 = f1.map((v, j) => (v - mu[j]) / sd[j]), pr = logisticProba(w, f2)
    const steps: (string | number)[][] = [['as typed', raw[0] ?? 'NaN', raw[1] as number], ['after imputer', +fmt(f1[0], 2), +fmt(f1[1], 2)], ['after scaler', +fmt(f2[0]), +fmt(f2[1])]]
    steps.forEach((s, k) => rec.f(() => ({ line: 6, note: k === 0 ? 'A new student arrives and walks through the same three steps.' : k === 1 ? `${raw[0] === null ? `Hours were missing, so the stored training median ${fmt(med[0], 2)} is used.` : 'Nothing is missing, so nothing changes.'}` : 'The stored training mean and std are applied. They are never recomputed from the new row.', row: [`new row ${s[0]}`, s[1], s[2]], panels: [{ kind: 'table', title: 'The new row', columns: ['stage', ...names], rows: steps.slice(0, k + 1), hiRows: [k] }] })))
    rec.f(() => ({ line: 6, note: `Score ${fmt(w[0] + w[1] * f2[0] + w[2] * f2[1])} through the sigmoid gives P(pass) = ${fmt(pr)}.`, vars: { 'P(pass)': fmt(pr) }, panels: [{ kind: 'bars', title: 'Prediction', domain: [0, 1], items: [{ label: 'fail', value: 1 - pr, tone: 'c1' }, { label: 'pass', value: pr, tone: 'c0' }] }] }))
    return { headline: `P(pass) = ${fmt(pr)} for the new student`, metrics: { 'P(pass)': fmt(pr), 'w hours': fmt(w[1]), 'w attendance': fmt(w[2]) }, columns: ['step', 'hours', 'attendance'] }
  },
  complexity: { time: 'sum of the steps', space: 'O(d) learned statistics', note: 'Each step stores only what it learned from the training rows.', model: n => n, sizes: [], gen: () => null },
}
