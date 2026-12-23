// Cross-checks the visualisers against scikit-learn, SciPy and pandas on the same data.
// The expected answers live in reference/reference.json; see reference/generate.py.
import { describe, expect, it } from 'vitest'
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
      near(num(run('logreg', c.data, { lr: 1, epochs: 400, C: 10 }).metrics?.accuracy) / 100, c.acc, 0.018)
      near(run('roc', c.data).metrics?.AUC, c.auc, 0.005)
    })
  })
  it('ROC-AUC with tied scores', () => near(run('roc', ref.ties.data).metrics?.AUC, ref.ties.auc, 2e-3))
  it('AdaBoost picks the same stumps, errors and votes', () => {
    const t = run('adaboost', ref.adaboost.data, { rounds: 12 })
    rows(t).forEach((r, m) => { near(r[2], ref.adaboost.errors[m], 2e-3); near(r[3], ref.adaboost.alphas[m], 5e-3) })
    near(num(t.metrics?.accuracy) / 100, ref.adaboost.acc, 1e-3)
  })
  it('SVM accuracy and support vectors', () => {
    for (const kernel of ['linear', 'rbf'] as const) {
      const t = run('svm', ref.svm.data, { kernel, C: 1, gamma: 0.5, passes: 20 })
      near(num(t.metrics?.accuracy) / 100, ref.svm[kernel].acc, 0.034)
      near(t.metrics?.['support vectors'], ref.svm[kernel].sv, 3)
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
