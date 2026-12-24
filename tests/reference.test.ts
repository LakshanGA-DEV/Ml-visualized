// Cross-checks the visualizers against scikit-learn, SciPy and pandas on the same data.
// The expected answers live in reference/reference.json; see reference/generate.py.
import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import { knobDefaults, MODEL_BY_ID, runExperiment, type ExpResult } from '../src/engine/experiments'
import { runAlgo } from '../src/engine/registry'
import type { Params, Trace } from '../src/engine/types'
import ref from './reference/reference.json'

const run = (id: string, data: unknown, p: Params = {}): Trace => runAlgo(id, data as never, p)
const num = (v: unknown) => parseFloat(String(v))
const near = (got: unknown, want: number, tol: number) => expect(Math.abs(num(got) - want), `got ${got}, reference ${want}`).toBeLessThanOrEqual(tol)
const rows = (t: Trace) => t.frames.filter(f => f.row).map(f => f.row!)
const table = (t: Trace, title: string) => {
  for (const f of t.frames) for (const p of f.panels) if (p.kind === 'table' && p.title === title) return p.rows
  throw new Error(`no table called ${title}`)
}

describe('regression', () => {
  ref.ols.forEach((c, i) => {
    it(`OLS coefficients and metrics, dataset ${i + 1}`, () => {
      const t = run('ols', c.data, { lr: 0.02, epochs: 400 })
      near(t.metrics?.w, c.w, 1e-3); near(t.metrics?.b, c.b, 1e-3); near(t.metrics?.['R²'], c.r2, 1e-3)
      const m = run('regmetrics', c.data)
      near(m.metrics?.MAE, c.mae, 1e-3); near(m.metrics?.RMSE, c.rmse, 1e-3); near(m.metrics?.['R²'], c.r2, 1e-3)
    })
    it(`gradient descent reaches the closed form, dataset ${i + 1}`, () => {
      const t = run('ols', c.data, { lr: 0.02, epochs: 400 })
      near(t.metrics?.['final MSE'], c.rmse ** 2, c.rmse ** 2 * 0.01)
    })
  })
  it('decision tree', () => {
    const t = run('treereg', ref.wave.data, { depth: 3, minLeaf: 2 })
    near(t.metrics?.MSE, ref.wave.tree_mse, 1e-3)
    expect(t.metrics?.leaves).toBe(ref.wave.tree_leaves)
  })
  it('gradient boosting', () => {
    near(run('gbrt', ref.wave.data, { stages: 30, lr: 0.3, depth: 2 }).metrics?.loss, ref.wave.gbrt_mse, 1e-3)
  })
})

describe('classification', () => {
  const [qx, qy] = ref.three.query
  it('KNN prediction', () => {
    for (const [k, c] of Object.entries(ref.three.knn)) expect(run('knn', ref.three.data, { k: +k, qx, qy }).metrics?.prediction).toBe(c)
  })
  it('Gaussian naive Bayes accuracy and posterior', () => {
    const t = run('gnb', ref.three.data, { qx, qy })
    near(num(t.metrics?.accuracy) / 100, ref.three.gnb_acc, 1e-3)
    const bars = t.frames.at(-1)!.panels.find(p => p.kind === 'bars')
    if (bars?.kind !== 'bars') throw new Error('no posterior panel')
    bars.items.forEach((b, c) => near(b.value, ref.three.gnb_posterior[c], 5e-3))
  })
  it('decision tree with Gini and entropy', () => {
    for (const criterion of ['gini', 'entropy'] as const) {
      const acc = num(run('dtree', ref.three.data, { depth: 3, minLeaf: 2, criterion }).metrics?.accuracy) / 100
      expect(ref.three.tree[criterion].some(v => Math.abs(v - acc) < 1e-3), `accuracy ${acc}`).toBe(true)
    }
  })
  ref.logreg.forEach((c, i) => {
    it(`logistic regression accuracy and AUC, dataset ${i + 1}`, () => {
      const m = run('logreg', c.data, { lr: 1, epochs: 400, C: 1 }).metrics
      near(num(m?.accuracy) / 100, c.acc_scaled, 0.018)
      if (i === 0) c.w.concat(c.b).forEach((v, j) => near(m?.[['exact w1', 'exact w2', 'exact b'][j]], v, 1.1e-3))
      const r = run('roc', c.data).metrics
      near(r?.AUC, c.auc, 1e-3); near(r?.AP, c.ap, 1e-3)
      const q = run('confusion', c.data, { thr: 0.5 }).metrics
      near(q?.precision, c.precision, 1e-3); near(q?.recall, c.recall, 1e-3); near(q?.F1, c.f1, 1e-3)
    })
  })
  it('ROC-AUC with tied scores', () => near(run('roc', ref.ties.data).metrics?.AUC, ref.ties.auc, 2e-3))
  it('AdaBoost picks the same stumps, errors and votes', () => {
    const t = run('adaboost', ref.adaboost.data, { rounds: 12 })
    rows(t).forEach((r, m) => { near(r[2], ref.adaboost.errors[m], 2e-3); near(r[3], ref.adaboost.alphas[m], 5e-3) })
    near(num(t.metrics?.accuracy) / 100, ref.adaboost.acc, 1e-3)
  })
  it('SVM accuracy and support vectors', () => {
    for (const kernel of ['linear', 'rbf', 'poly'] as const) {
      const t = run('svm', ref.svm.data, { kernel, C: 1, gamma: 0.5 })
      near(num(t.metrics?.accuracy) / 100, ref.svm[kernel].acc, 1e-3)
      expect(t.metrics?.['support vectors']).toBe(ref.svm[kernel].sv)
      near(t.metrics?.b, ref.svm[kernel].b, 3e-3)
    }
  })
  it('multinomial naive Bayes, including words it never saw', () => {
    for (const c of ref.mnb) near(run('mnb', null, { text: c.text, alpha: 1 }).metrics?.['P(spam)'], c.p_spam, 1e-3)
  })
})

describe('unsupervised', () => {
  it('k-means inertia', () => {
    for (const init of ['random', 'plus']) {
      const best = Math.min(...[1, 2, 3, 4, 5, 6].map(seed => num(run('kmeans', ref.blobs.data, { k: 3, init, maxIter: 20, seed }).metrics?.inertia)))
      near(best, ref.blobs.inertia, 0.01)
    }
  })
  it('silhouette', () => near(run('silhouette', ref.blobs.data, { k: 3 }).metrics?.silhouette, ref.blobs.silhouette, 1e-3))
  it('DBSCAN clusters and noise', () => expect(run('dbscan', ref.blobs.data, { eps: 0.6, minPts: 4 }).metrics).toEqual(ref.blobs.dbscan))
  it('agglomerative merge heights for every linkage', () => {
    for (const linkage of ['single', 'complete', 'average', 'ward'] as const) {
      const d = run('hierarchical', ref.linkage.data, { linkage, k: 3 }).frames.at(-1)!.panels.find(p => p.kind === 'dendro')
      if (d?.kind !== 'dendro') throw new Error('no dendrogram')
      d.merges.forEach((m, i) => near(m.h, ref.linkage[linkage][i], 1e-3))
    }
  })
  it('PCA variance, ratio and direction', () => {
    const t = run('pca', ref.pca.data, { iters: 15 })
    near(t.metrics?.['PC1 variance'], ref.pca.variance, 1e-3)
    near(num(t.metrics?.explained) / 100, ref.pca.ratio, 1e-3)
    const v = rows(t).at(-1)!
    near(Math.abs(num(v[1])), ref.pca.component[0], 1e-3); near(Math.abs(num(v[2])), ref.pca.component[1], 1e-3)
  })
  it('apriori itemsets and rules', () => {
    const t = run('apriori', ref.apriori.data, { minSup: 0.3, minConf: 0.6 })
    expect(t.metrics).toEqual({ itemsets: ref.apriori.itemsets, rules: ref.apriori.rules })
  })
})

describe('data preparation and ranking', () => {
  it('IQR fences', () => {
    const t = run('iqr', ref.iqr.data, { k: 1.5 })
    near(t.metrics?.Q1, ref.iqr.q1, 0.01); near(t.metrics?.Q3, ref.iqr.q3, 0.01)
    expect(rows(t)).toHaveLength(ref.iqr.outliers)
  })
  it('describe() matches pandas', () => {
    table(run('eda', ref.table.data), 'df.describe()').forEach((r, j) => {
      near(r[2], ref.table.mean[j], 0.01); near(r[3], ref.table.std[j], 0.01); near(r[6], ref.table.median[j], 0.01)
    })
  })
  it('KNN imputation matches KNNImputer', () => {
    table(run('impute', ref.table.data, { strategy: 'knn' }), 'After').forEach((r, i) => r.forEach((v, j) => near(v, ref.table.knn[i][j], 0.051)))
  })
  it('NDCG@k', () => {
    const p = { recs: 'a,b,c,d,e,f,g,h,i,j', rel: 'b,d,f,j' }
    for (const [k, v] of Object.entries(ref.ndcg)) near(run('reckit', null, { ...p, k: +k }).headline.split('NDCG@')[1].split(' ')[1], v, 1e-3)
  })
})

// ---------------- added in v2 ----------------
const internal = JSON.parse(readFileSync('tests/reference/internal.json', 'utf8'))
const bars = (t: Trace, title: string) => {
  for (const f of t.frames) for (const p of f.panels) if (p.kind === 'bars' && p.title === title) return p.items.map(b => b.value)
  throw new Error(`no bars called ${title}`)
}

describe('more classifiers', () => {
  it('softmax reaches the multinomial optimum', () => near(run('softmax', ref.three.data).metrics?.['exact cross-entropy'], ref.softmax.loss, 1e-3))
  it('one-vs-rest and one-vs-one accuracy', () => {
    for (const scheme of ['ovr', 'ovo'] as const) near(num(run('ovr', ref.three.data, { scheme }).metrics?.accuracy) / 100, ref.multiclass[scheme], 1e-3)
  })
  it('gradient-boosted classification log-loss', () => {
    const got = num(run('gbclf', ref.adaboost.data, { stages: 20, lr: 0.3, depth: 2 }).metrics?.['log-loss'])
    expect(ref.gbclf.loss.some(v => Math.abs(v - got) < 1e-3), `got ${got}, scikit-learn ${ref.gbclf.loss}`).toBe(true)
  })
  it('label spreading gives every point the same label', () => {
    const p = run('labelprop', ref.spread.data, { known: 2, k: 6, alpha: 0.9, iters: 25 }).frames.at(-1)!.panels[0]
    if (p.kind !== 'plane') throw new Error('no plot')
    expect(p.points!.map(q => q.c)).toEqual(ref.spread.labels)
  })
  it('pipeline probabilities', () => {
    for (const c of ref.pipeline) near(run('pipeline', null, { hours: c.hours, att: c.att }).metrics?.['P(pass)'], c.p, 1e-3)
  })
})

describe('boosting libraries', () => {
  ref.xgb.forEach((c, i) => it(`XGBoost training error, settings ${i + 1}`, () => near(run('xgb', ref.wave.data, c.params).metrics?.MSE, c.mse, 2e-4)))
  it('leaf-wise growth equals best-first trees', () => {
    for (const [k, v] of Object.entries(ref.leafwise)) near(run('lgbm', ref.wave.data, { growth: 'leaf', leaves: +k, bins: 64, minLeaf: 2 }).metrics?.['leaf-wise SSE'], v, 1.1e-3)
  })
  it('ordered target statistics follow the CatBoost formula', () => {
    expect(run('catts', null, { cats: 'a,b,a,a,b', ys: '1,0,0,1,1', prior: 0.5 }).headline).toBe('Ordered encoding: 0.5, 0.5, 0.75, 0.5, 0.25')
  })
})

describe('regression details', () => {
  it('Huber fit agrees with statsmodels RLM', () => {
    const r = rows(run('huber', ref.huber.data, { eps: 1.35, iters: 60 })).at(-1)!
    near(r[1], ref.huber.w, 1.1e-3); near(r[2], ref.huber.b, 1.1e-3)
  })
  for (const penalty of ['lasso', 'enet', 'ridge'] as const) it(`${penalty} coefficients on the path`, () => {
    const r = rows(run('regpath', null, { penalty, l1: 0.5, seed: 2 }))[ref.path.row]
    String(r[2]).split(', ').forEach((v, j) => near(v, ref.path[penalty][j], 6e-3))
  })
  ref.residuals.forEach((c, i) => it(`residual tests agree with statsmodels and SciPy, dataset ${i + 1}`, () => {
    const m = run('assumptions', c.data).metrics!
    near(m.LM, c.lm, 1e-3); near(m['p (BP)'], c.p_bp, 1e-4); near(m.DW, c.dw, 1e-3); near(m.JB, c.jb, 1e-3); near(m['p (JB)'], c.p_jb, 1e-4); near(m['F for x²'], c.f, 2e-3)
  }))
  it('engineered features give the same R²', () => bars(run('feateng', null, { seed: 6 }), 'R² of the same linear model').length && Object.values(run('feateng', null, { seed: 6 }).metrics!).forEach((v, i) => near(v, ref.feateng[i], 1e-3)))
  it('separate and chained outputs', () => {
    for (const base of ['tree', 'linear'] as const) { const m = run('multiout', null, { base, seed: 1 }).metrics!; near(m['R² y1'], ref.multiout[base].y1, 1e-3); near(m.separate, ref.multiout[base].separate, 1e-3); near(m.chain, ref.multiout[base].chain, 1e-3) }
  })
  it('LIME coefficients equal a weighted ridge fit', () => { const m = run('lime', null, { x0: 0.6, y0: 0.4, width: 0.7, seed: 2 }).metrics!; near(m['coef x'], ref.lime[0], 2e-4); near(m['coef y'], ref.lime[1], 2e-4) })
})

describe('structure, time and decisions', () => {
  it('isolation forest ranks and scores points like scikit-learn', () => {
    const n = ref.iforest.scores.length, got = new Map(rows(run('iforest', ref.iforest.data, { trees: 300, seed: 3 })).map(r => [Number(r[1]), num(r[3])]))
    const want = ref.iforest.scores.map((s, i) => ({ s, i })).sort((a, b) => b.s - a.s)
    expect(n).toBe(63)
    expect([...got.keys()].slice(0, 3).sort()).toEqual(want.slice(0, 3).map(w => w.i).sort())
    got.forEach((s, i) => near(s, ref.iforest.scores[i], 0.03))
  })
  it('TimeSeriesSplit folds start at the same rows', () => {
    for (const [key, starts] of Object.entries(ref.tscv)) {
      const [n, k] = key.split(',').map(Number), h = run('kfold', Array.from({ length: n }, (_, i) => ({ x: Math.sin(i), y: Math.cos(i * 2), label: i % 2 })), { k, scheme: 'time' }).frames.at(-1)!.panels[0]
      if (h.kind !== 'heat') throw new Error('no fold map')
      expect(h.values.map(r => r.indexOf(1))).toEqual(starts)
    }
  })
  it('inertia and silhouette for every k', () => {
    rows(run('elbow', ref.blobs.data, { maxK: 6 })).forEach((r, i) => { near(r[1], ref.elbow[i].inertia, 0.02); if (i) near(r[2], ref.elbow[i].silhouette as number, 2e-3) })
  })
  it('singular values', () => { for (const [img, s] of Object.entries(ref.svd)) rows(run('svd', null, { img, rank: 12 })).forEach((r, i) => near(r[1], s[i], 1e-3)) })
  it('ANOVA F scores', () => rows(run('selectk', null, { seed: 9 })).forEach((r, i) => near(r[1], ref.anova[i], 0.006)))
  it('Kolmogorov-Smirnov statistic and p-value', () => { const m = run('drift', null, { shift: 0.6, n: 120 }).metrics!; near(m.D, ref.ks.d, 1e-3); near(m.p, ref.ks.p, 1e-3) })
  it('forecast errors for all three methods', () => { for (const method of ['ses', 'ma', 'ar'] as const) near(run('forecast', internal.series, { method, window: 12, alpha: 0.3, horizon: 12 }).metrics?.MAE, ref.forecast[method], 1.1e-3) })
  it('Bayesian optimisation picks the same points as a scikit-learn Gaussian process', () => rows(run('bayesopt', null, { iters: 5, kappa: 2, ls: 1 })).forEach((r, i) => near(r[1], ref.bayesopt[i], 0.006)))
  it('value iteration equals the linear-programming solution', () => near(run('valueiter', null, { gamma: 0.9, noise: 0.2, iters: 40 }).headline.split('=')[1], ref.mdp, 1e-3))
})

describe('concept visualizers', () => {
  it('supervised learning scores the new rows like scikit-learn', () => near(run('supervised', undefined).metrics?.['accuracy on new rows'], 100 * ref.supervised, 0.06))
  it('regression and classification on the same students', () => {
    const m = run('regcls', null).metrics!
    near(m.slope, ref.regcls.slope, 1e-3); near(m.intercept, ref.regcls.intercept, 1e-3); near(m.MAE, ref.regcls.mae, 6e-3); near(m['P(pass)'], ref.regcls.p, 1e-3); near(m.accuracy, 100 * ref.regcls.acc, 0.06)
  })
  it('ridge weights and errors for every value of the knob', () => rows(run('knobs', undefined)).forEach((r, i) => { const w = ref.knobs[i]; expect(r[0]).toBe(w.alpha); near(r[1], w.largest, 0.02); near(r[2], w.train, 1e-3); near(r[3], w.val, 1e-3) }))
  it('logged scores of the nearest-neighbour runs', () => { const log = table(run('tracking', null), 'Experiment log'), t = rows(run('tracking', null)); expect(log.length).toBeGreaterThan(0); [1, 5, 15].forEach((k, i) => near(t[i][4], 100 * ref.log[String(k) as '1'], 0.06)) })
  it('unsupervised: groups, direction and the loneliest points', () => {
    const t = run('unsup', ref.blobs.data, { k: 3, rare: 4 }), r = rows(t)
    near(t.metrics?.['share of spread'], 100 * ref.unsup.share, 0.06); near(String(r[0][2]).split(' ')[1], ref.unsup.inertia, 0.02)
    expect(String(r[2][1]).match(/\d+/g)!.map(Number).sort()).toEqual([...ref.unsup.rare].sort())
  })
})

describe('Experiments page on real data', () => {
  for (const name of ['iris', 'cancer', 'diabetes'] as const) it(`${name}: the same score as scikit-learn in every fold`, () => {
    const D = JSON.parse(readFileSync(`src/content/data/${name}.json`, 'utf8')), want = ref.experiments[name] as unknown as Record<string, number[]>, got: ExpResult[] = []
    runExperiment({ task: D.task, X: D.X, y: D.y, k: D.classes?.length ?? 0, folds: 5, seed: 1, models: Object.keys(want).map(id => ({ id, params: knobDefaults(MODEL_BY_ID[id]) })) }, r => got.push(r), internal.folds[name])
    for (const r of got) r.scores.forEach((s, f) => near(s, want[r.id][f], 1e-6))
    // scikit-learn stores tree inputs as 32-bit floats, which can move a row that sits exactly on a threshold
    if (name === 'diabetes') runExperiment({ task: 'regress', X: D.X.map((x: number[]) => x.map(Math.fround)), y: D.y, k: 0, folds: 5, seed: 1, models: [{ id: 'r-tree', params: { depth: 3, leaf: 5 } }] }, r => r.scores.forEach((s, f) => expect(ref.experiments.diabetes_tree[f].some(v => Math.abs(v - s) < 1e-6), `fold ${f}: ${s}`).toBe(true)), internal.folds[name])
  })
})
