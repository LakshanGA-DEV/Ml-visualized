import { blobs, linearish, moons, twoClassOverlap } from '../datasets'
import { argmax, dist2, extent, lstsq, mean, r2score, range, regionGrid, rng } from '../math'
import { binaryLabels, knnPredict, logisticFit, logisticProba, toXY } from '../models'
import { classLegend, fmt, pts2scene } from '../scene'
import type { Algo, Pt, XY } from '../types'

// ============ Regression metrics ============
export const regmetrics: Algo = {
  id: 'regmetrics',
  name: 'Regression metrics: MAE, RMSE, R²',
  topics: ['M066'],
  data: 'points',
  params: [],
  presets: [{ id: 'line', name: 'Noisy line', make: s => linearish(12, s, 1.2, 1, 1.5) }, { id: 'out', name: 'Line with an outlier', make: s => linearish(12, s, 1.2, 1, 1, 1) }],
  code: [
    'e = y - y_pred',
    'MAE  = mean(|e|)                       # typical error, robust',
    'RMSE = sqrt(mean(e²))                  # punishes big misses',
    'R2   = 1 - sum(e²) / sum((y - mean(y))²)   # share of variance explained',
  ],
  run(pts: Pt[], _p, rec) {
    const [b, w] = lstsq(pts.map(q => [1, q.x]), pts.map(q => q.y)), e = extent(pts)
    const pred = pts.map(q => w * q.x + b), err = pts.map((q, i) => q.y - pred[i])
    const rows: (string | number)[][] = []
    pts.forEach((q, i) => {
      rows.push([i, fmt(q.y, 2), fmt(pred[i], 2), fmt(err[i], 2), fmt(err[i] ** 2, 2)])
      if (i < 12) rec.f(() => ({ line: 1, note: `Point ${i}: actual ${fmt(q.y, 2)}, predicted ${fmt(pred[i], 2)}, error ${fmt(err[i], 2)}.`, vars: { i, y: fmt(q.y, 2), y_pred: fmt(pred[i], 2), e: fmt(err[i], 2) }, row: [i, fmt(q.y, 2), fmt(pred[i], 2), fmt(err[i], 2), fmt(err[i] ** 2, 2)], panels: [{ kind: 'plane', x: e.x, y: e.y, lines: [{ x1: e.x[0], y1: w * e.x[0] + b, x2: e.x[1], y2: w * e.x[1] + b, tone: 'accent', w: 2 }, { x1: q.x, y1: q.y, x2: q.x, y2: pred[i], tone: 'bad', w: 2 }], points: pts2scene(pts, (_, j) => ({ c: -1, tone: 'c0', ring: j === i ? 'accent' : undefined })) }] }))
    })
    const mae = mean(err.map(Math.abs)), rmse = Math.sqrt(mean(err.map(v => v * v))), r2 = r2score(pts.map(q => q.y), pred)
    rec.f(() => ({ line: 2, note: `MAE = ${fmt(mae)}: on average predictions are off by this much.`, vars: { MAE: fmt(mae) }, panels: [] }))
    rec.f(() => ({ line: 3, note: `RMSE = ${fmt(rmse)}. RMSE ≥ MAE always; a big gap means a few large errors.`, vars: { RMSE: fmt(rmse) }, panels: [] }))
    rec.f(() => ({ line: 4, note: `R² = ${fmt(r2)}: the line explains ${fmt(r2 * 100, 1)}% of the variance in y.`, vars: { R2: fmt(r2) }, panels: [{ kind: 'bars', title: 'Metrics', items: [{ label: 'MAE', value: mae, tone: 'c0' }, { label: 'RMSE', value: rmse, tone: 'c1' }, { label: 'R²', value: r2, tone: 'c2' }] }] }))
    return { headline: `MAE ${fmt(mae)}, RMSE ${fmt(rmse)}, R² ${fmt(r2)}`, metrics: { MAE: fmt(mae), RMSE: fmt(rmse), 'R²': fmt(r2) }, columns: ['i', 'y', 'ŷ', 'error', 'error²'] }
  },
  complexity: { time: 'O(n)', space: 'O(1)', note: 'One pass over the predictions.', model: n => n, sizes: [], gen: () => null },
}

// ============ Confusion matrix & classification metrics ============
export const confusion: Algo = {
  id: 'confusion',
  name: 'Confusion matrix, precision, recall, F1',
  topics: ['M067', 'M068'],
  data: 'labeled',
  params: [{ key: 'thr', label: 'Decision threshold', type: 'range', min: 0.05, max: 0.95, step: 0.05, default: 0.5 }],
  presets: [{ id: 'ov', name: 'Overlapping classes', make: s => twoClassOverlap(60, s, 1.2, 0.35) }],
  code: [
    'proba = model.predict_proba(X)[:, 1]',
    'y_pred = proba >= threshold',
    'TP, FP, FN, TN = confusion_matrix(y, y_pred).ravel()',
    'precision = TP / (TP + FP)              # of predicted positives, how many real',
    'recall    = TP / (TP + FN)              # of real positives, how many found',
    'F1 = 2 * P * R / (P + R)',
  ],
  run(pts: Pt[], p, rec) {
    const X = toXY(pts), { y, note: classNote } = binaryLabels(pts), e = extent(pts), thr = +p.thr
    const w = logisticFit(X, y), pr = X.map(x => logisticProba(w, x))
    const yp = pr.map(v => (v >= thr ? 1 : 0))
    let TP = 0, FP = 0, FN = 0, TN = 0
    const cm = (): (number | null)[][] => [[TN, FP], [FN, TP]]
    const heat = () => ({ kind: 'heat' as const, title: 'Confusion matrix (rows: actual, cols: predicted)', rows: ['actual 0', 'actual 1'], cols: ['pred 0', 'pred 1'], values: cm(), scale: 'seq' as const, fmt: 0, texts: [[`TN ${TN}`, `FP ${FP}`], [`FN ${FN}`, `TP ${TP}`]] })
    rec.f(() => ({ line: 2, note: `Threshold ${thr}: points in the pink region are predicted positive.${classNote}`, panels: [{ kind: 'plane', x: e.x, y: e.y, legend: classLegend(2), region: { ...regionGrid(e.x, e.y, (a, b) => (logisticProba(w, [a, b]) >= thr ? 1 : 0)), o: 0.15 }, points: pts2scene(pts, (_, i) => ({ c: y[i] })) }] }))
    y.forEach((t, i) => {
      if (t && yp[i]) TP++; else if (!t && yp[i]) FP++; else if (t && !yp[i]) FN++; else TN++
      const kind = t && yp[i] ? 'TP' : !t && yp[i] ? 'FP' : t ? 'FN' : 'TN'
      if (i < 16) rec.f(() => ({ line: 3, note: `Point ${i}: actual ${t}, p = ${fmt(pr[i], 2)} → predicted ${yp[i]}: ${kind}.`, vars: { i, actual: t, proba: fmt(pr[i], 2), predicted: yp[i], cell: kind }, panels: [heat()] }))
    })
    if (y.length > 16) rec.f(() => ({ line: 3, note: `The other ${y.length - 16} point(s) are counted the same way. All ${y.length} together: ${TP} TP, ${FP} FP, ${FN} FN, ${TN} TN.`, vars: { TP, FP, FN, TN }, panels: [heat()] }))
    const P = TP / Math.max(1, TP + FP), R = TP / Math.max(1, TP + FN), F1 = (2 * P * R) / Math.max(1e-9, P + R), acc = (TP + TN) / y.length
    rec.f(() => ({ line: 4, note: `Precision ${fmt(P)}: of ${TP + FP} predicted positives, ${TP} were real.`, vars: { precision: fmt(P) }, row: ['precision', fmt(P)], panels: [heat()] }))
    rec.f(() => ({ line: 5, note: `Recall ${fmt(R)}: of ${TP + FN} real positives, ${TP} were found. Lower the threshold to raise recall.`, vars: { recall: fmt(R) }, row: ['recall', fmt(R)], panels: [heat()] }))
    rec.f(() => ({ line: 6, note: `F1 ${fmt(F1)} balances the two. Accuracy is ${fmt(acc)}.`, vars: { F1: fmt(F1), accuracy: fmt(acc) }, row: ['F1', fmt(F1)], panels: [heat(), { kind: 'bars', title: 'Metrics', domain: [0, 1], items: [{ label: 'precision', value: P, tone: 'c0' }, { label: 'recall', value: R, tone: 'c1' }, { label: 'F1', value: F1, tone: 'c2' }, { label: 'accuracy', value: acc, tone: 'muted' }] }] }))
    return { headline: `P ${fmt(P)} · R ${fmt(R)} · F1 ${fmt(F1)} at threshold ${thr}`, metrics: { TP, FP, FN, TN, precision: fmt(P), recall: fmt(R), F1: fmt(F1) }, columns: ['metric', 'value'] }
  },
  complexity: { time: 'O(n)', space: 'O(1)', note: 'Four counters.', model: n => n, sizes: [], gen: () => null },
}

// ============ ROC and PR curves ============
export const roc: Algo = {
  id: 'roc',
  name: 'ROC-AUC and precision-recall curves',
  topics: ['M069'],
  data: 'labeled',
  params: [],
  presets: [{ id: 'ov', name: 'Overlapping classes', make: s => twoClassOverlap(60, s, 1.1, 0.4) }, { id: 'sep', name: 'Well separated', make: s => twoClassOverlap(60, s, 2.2, 0.4) }],
  code: [
    'scores = model.predict_proba(X)[:, 1]',
    'for t in sorted(scores, descending):',
    '    TPR = TP/P; FPR = FP/N             # one ROC point per threshold',
    '    precision = TP/(TP+FP); recall = TPR',
    'AUC = area under ROC (trapezoids)       # P(random pos ranked above random neg)',
  ],
  run(pts: Pt[], _p, rec) {
    const X = toXY(pts), { y, ok, note: classNote } = binaryLabels(pts)
    if (!ok) {
      rec.f(() => ({ line: 1, note: 'ROC needs both positive and negative examples. Add points of a second class.', panels: [{ kind: 'plane', ...extent(pts), points: pts2scene(pts) }] }))
      return { headline: 'Need two classes for a ROC curve' }
    }
    const w = logisticFit(X, y), s = X.map(x => logisticProba(w, x))
    const order = range(y.length).sort((a, b) => s[b] - s[a])
    const P = y.filter(v => v).length, N = y.length - P
    let TP = 0, FP = 0
    const rocPts: XY[] = [[0, 0]], prPts: XY[] = []
    const panels = () => [
      { kind: 'plane' as const, title: 'ROC curve', x: [0, 1] as XY, y: [0, 1] as XY, xLabel: 'false positive rate', yLabel: 'true positive rate', paths: [{ pts: [[0, 0], [1, 1]] as XY[], tone: 'muted' as const, dash: true, w: 1 }, { pts: rocPts.slice(), tone: 'accent' as const, w: 2.5 }], points: [{ x: rocPts[rocPts.length - 1][0], y: rocPts[rocPts.length - 1][1], c: -1, tone: 'accent' as const, r: 5 }] },
      { kind: 'plane' as const, title: 'Precision-recall curve', x: [0, 1] as XY, y: [0, 1.02] as XY, xLabel: 'recall', yLabel: 'precision', paths: [{ pts: [[0, P / y.length], [1, P / y.length]] as XY[], tone: 'muted' as const, dash: true, w: 1 }, { pts: prPts.slice(), tone: 'cyan' as const, w: 2.5 }] },
    ]
    rec.f(() => ({ line: 1, note: `Score every point with a logistic model, then sweep the threshold from high to low.${classNote}`, panels: panels() }))
    // points with the same score cross the threshold together, otherwise their order would change the AUC
    const groups: number[][] = []
    for (const i of order) { const g = groups[groups.length - 1]; if (g && Math.abs(s[g[0]] - s[i]) < 1e-9) g.push(i); else groups.push([i]) }
    groups.forEach((grp, k) => {
      const i = grp[0], up = grp.filter(j => y[j]).length, right = grp.length - up
      TP += up; FP += right
      rocPts.push([FP / N, TP / P]); prPts.push([TP / P, TP / (TP + FP)])
      if (k < 25 || k % 4 === 0 || k === groups.length - 1) rec.f(() => ({ line: 3, note: `Threshold ${fmt(s[i], 3)}: ${grp.length === 1 ? `a ${up ? 'positive (step up)' : 'negative (step right)'} crosses it` : `${grp.length} points share this score and cross together (${up} up, ${right} right)`}. TPR ${fmt(TP / P)}, FPR ${fmt(FP / N)}.`, vars: { threshold: fmt(s[i], 3), TP, FP, TPR: fmt(TP / P), FPR: fmt(FP / N) }, panels: panels() }))
    })
    let auc = 0
    for (let k = 1; k < rocPts.length; k++) auc += ((rocPts[k][0] - rocPts[k - 1][0]) * (rocPts[k][1] + rocPts[k - 1][1])) / 2
    // step-wise sum, the way average_precision_score does it
    const ap = prPts.reduce((s2, [r1, p1], k) => s2 + (r1 - (k ? prPts[k - 1][0] : 0)) * p1, 0)
    rec.f(() => ({ line: 5, note: `AUC = ${fmt(auc)}, average precision = ${fmt(ap)}. 0.5 is a coin flip, 1.0 is perfect ranking. On rare positives, also read the PR curve.`, vars: { AUC: fmt(auc), AP: fmt(ap) }, row: ['ROC-AUC', fmt(auc)], panels: panels() }))
    rec.f(() => ({ line: 5, note: `A model that guesses at random has average precision ${fmt(P / y.length)}, the share of positives.`, row: ['average precision', fmt(ap)], panels: [] }))
    return { headline: `ROC-AUC ${fmt(auc)}`, metrics: { AUC: fmt(auc), AP: fmt(ap), positives: P, negatives: N }, columns: ['metric', 'value'] }
  },
  complexity: { time: 'O(n log n) (sort by score)', space: 'O(n)', note: 'One sort, then one sweep.', model: n => n * Math.log2(n), sizes: [], gen: () => null },
}

// ============ Learning curves ============
export const lcurve: Algo = {
  id: 'lcurve',
  name: 'Learning curves',
  topics: ['M072', 'M012'],
  data: 'labeled',
  params: [{ key: 'k', label: 'KNN k (1 = high variance)', type: 'range', min: 1, max: 25, step: 1, default: 1 }],
  presets: [{ id: 'moons', name: 'Moons (120 points)', make: s => moons(120, s, 0.25) }],
  code: [
    'for size in [10%, 20%, ..., 100%] of the training set:',
    '    model.fit(X_train[:size], y_train[:size])',
    '    train_score = model.score(X_train[:size], y_train[:size])',
    '    val_score = model.score(X_val, y_val)',
    'gap large → variance (more data helps);  both low → bias',
  ],
  run(pts: Pt[], p, rec) {
    const g = rng(3), idx = g.shuffle(range(pts.length)), nv = Math.round(pts.length * 0.3)
    const va = idx.slice(0, nv).map(i => pts[i]), tr = idx.slice(nv).map(i => pts[i])
    const tc: XY[] = [], vc: XY[] = []
    for (let f = 1; f <= 10; f++) {
      const m = Math.max(+p.k, Math.round((tr.length * f) / 10)), sub = tr.slice(0, m)
      const kk = Math.min(+p.k, sub.length)
      const ts = mean(sub.map(q => (knnPredict(sub, q.x, q.y, kk) === q.label ? 1 : 0))), vs = mean(va.map(q => (knnPredict(sub, q.x, q.y, kk) === q.label ? 1 : 0)))
      tc.push([m, ts]); vc.push([m, vs])
      const a = tc.slice(), b = vc.slice()
      rec.f(() => ({ line: 4, note: `${m} training rows: train ${fmt(ts, 3)}, validation ${fmt(vs, 3)}, gap ${fmt(ts - vs, 3)}.`, vars: { size: m, train: fmt(ts, 3), val: fmt(vs, 3) }, row: [m, fmt(ts, 3), fmt(vs, 3), fmt(ts - vs, 3)], panels: [{ kind: 'plane', title: 'Learning curve', x: [0, tr.length], y: [Math.min(0.4, ...b.map(q => q[1] - 0.05)), 1.02], xLabel: 'training examples', yLabel: 'accuracy', legend: [{ tone: 'c0', label: 'train' }, { tone: 'c1', label: 'validation' }], paths: [{ pts: a, tone: 'c0', w: 2 }, { pts: b, tone: 'c1', w: 2 }], points: [...a.map(([x, v]) => ({ x, y: v, c: 0, r: 3 })), ...b.map(([x, v]) => ({ x, y: v, c: 1, r: 3 }))] }] }))
    }
    const gap = tc[9][1] - vc[9][1]
    rec.f(() => ({ line: 5, note: gap > 0.08 ? `A gap of ${fmt(gap, 3)} remains: the model overfits, so more data or a simpler model (higher k) would help.` : `Curves meet (gap ${fmt(gap, 3)}). More data will not help much; a richer model might.`, panels: [] }))
    return { headline: `Final train ${fmt(tc[9][1], 3)} vs validation ${fmt(vc[9][1], 3)}`, columns: ['rows', 'train', 'validation', 'gap'] }
  },
  complexity: { time: 'O(steps · cost(fit + score))', space: 'O(n)', note: 'Ten retrainings at growing sizes.', model: n => n * n, sizes: [], gen: () => null },
}

// ============ Permutation importance ============
export const permimp: Algo = {
  id: 'permimp',
  name: 'Permutation feature importance',
  topics: ['M073'],
  data: 'none',
  params: [{ key: 'repeats', label: 'Shuffles per feature', type: 'range', min: 1, max: 30, step: 1, default: 10 }, { key: 'twin', label: 'Correlated features', type: 'select', default: 'no', options: [{ value: 'no', label: 'None' }, { value: 'yes', label: 'x3 is almost a copy of x0' }] }, { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 4 }],
  presets: [{ id: 'f', name: '5 features: 2 strong, 1 weak, 2 noise', make: () => null }],
  code: [
    'base = model.score(X_val, y_val)',
    'for j in features:',
    '    for r in range(repeats):',
    '        X_perm = X_val.copy(); shuffle column j',
    '        drop[j] += base - model.score(X_perm, y_val)',
    'importance[j] = mean drop                 # model-agnostic',
  ],
  run(_d, p, rec) {
    const g = rng(+p.seed), n = 200, beta = [2, -1.5, 0.5, 0, 0]
    const draw = () => { const X = range(n).map(() => { const x = range(5).map(() => g.normal()); if (p.twin === 'yes') x[3] = x[0] + 0.1 * x[3]; return x }); return { X, y: X.map(x => (x.reduce((s, v, j) => s + v * beta[j], 0) + g.normal() * 0.5 > 0 ? 1 : 0)) } }
    const train = draw(), { X, y } = draw() // importance is measured on rows the model never saw
    const w = logisticFit(train.X, train.y)
    const score = (M: number[][]) => mean(M.map((x, i) => ((logisticProba(w, x) >= 0.5 ? 1 : 0) === y[i] ? 1 : 0)))
    const base = score(X)
    rec.f(() => ({ line: 1, note: `Baseline accuracy on ${n} validation rows: ${fmt(base, 3)}. True weights are [${beta.join(', ')}].`, vars: { base: fmt(base, 3) }, panels: [] }))
    const imp: number[] = []
    for (let j = 0; j < 5; j++) {
      let drop = 0
      for (let rr = 0; rr < +p.repeats; rr++) { const col = g.shuffle(X.map(x => x[j])); drop += base - score(X.map((x, i) => x.map((v, k) => (k === j ? col[i] : v)))) }
      imp.push(drop / +p.repeats)
      const snap = imp.slice(), jj = j
      rec.f(() => ({ line: 5, note: `Shuffling x${jj} breaks its link to y: ${snap[jj] > 0.0005 ? `accuracy drops by ${fmt(snap[jj], 3)} on average` : `accuracy does not drop (${fmt(snap[jj], 3)}), so the model does not need it`}.`, vars: { feature: `x${jj}`, 'mean drop': fmt(snap[jj], 3) }, row: [`x${jj}`, beta[jj], fmt(snap[jj], 3)], panels: [{ kind: 'bars', title: 'Permutation importance', items: snap.map((v, k) => ({ label: `x${k}`, value: v, tone: k === jj ? 'accent' : 'c0' })) }] }))
    }
    if (p.twin === 'yes') rec.f(() => ({ line: 6, note: 'x0 and x3 carry the same information, so the model splits its weight between them and shuffling one alone hides part of the real importance. Drop or group correlated features before you read this chart.', panels: [] }))
    return { headline: `Most important: x${argmax(imp)}`, columns: ['feature', 'true weight', 'importance'] }
  },
  complexity: { time: 'O(d · repeats · cost(score))', space: 'O(n · d)', note: 'No retraining needed, only re-scoring.', model: n => n, sizes: [], gen: () => null },
}

// ============ Exact Shapley values ============
export const shapley: Algo = {
  id: 'shapley',
  name: 'Shapley values (SHAP from scratch)',
  topics: ['M074'],
  data: 'none',
  params: [
    { key: 'a', label: 'Feature a value', type: 'range', min: -3, max: 3, step: 0.5, default: 2 },
    { key: 'b', label: 'Feature b value', type: 'range', min: -3, max: 3, step: 0.5, default: -1 },
    { key: 'c', label: 'Feature c value', type: 'range', min: -3, max: 3, step: 0.5, default: 1 },
  ],
  presets: [{ id: 'm', name: 'f = 2a − b + a·c (has an interaction)', make: () => null }],
  code: [
    'f(x) = 2a - b + a*c;  baseline = f(0, 0, 0)',
    'for feature i:',
    '    for every subset S of the other features:',
    '        gain = f(S ∪ {i}) - f(S)            # missing features set to baseline',
    '        phi[i] += |S|! (M-|S|-1)! / M! * gain',
    'sum(phi) == f(x) - baseline              # efficiency property',
  ],
  run(_d, p, rec) {
    const x = [+p.a, +p.b, +p.c], names = ['a', 'b', 'c'], M = 3
    const f = (v: number[]) => 2 * v[0] - v[1] + v[0] * v[2]
    const val = (S: number[]) => f(range(M).map(j => (S.includes(j) ? x[j] : 0)))
    const fact = (k: number): number => (k <= 1 ? 1 : k * fact(k - 1))
    const phi = [0, 0, 0]
    for (let i = 0; i < M; i++) {
      const others = range(M).filter(j => j !== i)
      for (let mask = 0; mask < 1 << others.length; mask++) {
        const S = others.filter((_, k) => mask & (1 << k))
        const wgt = (fact(S.length) * fact(M - S.length - 1)) / fact(M), gain = val([...S, i]) - val(S)
        phi[i] += wgt * gain
        const ph = phi.slice(), ii = i
        rec.f(() => ({ line: 5, note: `Adding ${names[ii]} to {${S.map(j => names[j]).join(', ')}} changes f by ${fmt(gain, 2)} (weight ${fmt(wgt, 3)}).`, vars: { feature: names[ii], S: `{${S.map(j => names[j]).join(', ')}}`, gain: fmt(gain, 2), weight: fmt(wgt, 3), [`phi[${names[ii]}]`]: fmt(ph[ii], 3) }, row: [names[ii], `{${S.map(j => names[j]).join(', ')}}`, fmt(gain, 2), fmt(wgt, 3)], panels: [{ kind: 'bars', title: 'Shapley values so far', items: ph.map((v, k) => ({ label: names[k], value: v, tone: v >= 0 ? 'c0' : 'c1', hi: k === ii })) }] }))
      }
    }
    rec.f(() => ({ line: 6, note: `φ = [${phi.map(v => fmt(v, 2)).join(', ')}] sums to ${fmt(phi.reduce((s, v) => s + v, 0), 2)} = f(x) − f(baseline) = ${fmt(f(x) - f([0, 0, 0]), 2)}. The a·c interaction is split fairly between a and c.`, panels: [{ kind: 'bars', title: 'Final contributions to this prediction', items: phi.map((v, k) => ({ label: names[k], value: v, tone: v >= 0 ? 'c0' : 'c1' })) }] }))
    return { headline: `φ = ${phi.map((v, k) => `${names[k]}: ${fmt(v, 2)}`).join(', ')}`, columns: ['feature', 'coalition', 'gain', 'weight'] }
  },
  complexity: { time: 'O(2^M · M) exact', space: 'O(M)', note: 'Exact Shapley is exponential; SHAP and LIME approximate it.', model: n => 2 ** Math.min(n, 30), sizes: [], gen: () => null },
}

// ============ Reproducibility: seeds ============
export const seeds: Algo = {
  id: 'seeds',
  name: 'Reproducibility: random seeds',
  topics: ['M075'],
  data: 'points',
  params: [{ key: 'runs', label: 'Runs', type: 'range', min: 2, max: 8, step: 1, default: 5 }, { key: 'fixed', label: 'random_state', type: 'select', default: 'none', options: [{ value: 'none', label: 'None (changes every run)' }, { value: '42', label: '42 (fixed)' }] }],
  presets: [{ id: 'b', name: 'Four close blobs', make: s => blobs(60, 4, s, 1.1, false) }],
  code: [
    'for run in range(runs):',
    '    seed = 42 if fixed else new random seed',
    '    labels = KMeans(k=4, init="random", random_state=seed).fit_predict(X)',
    '    log(seed, inertia)                     # e.g. mlflow.log_metric',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), out: number[] = []
    for (let run = 0; run < +p.runs; run++) {
      const seed = p.fixed === 'none' ? 1000 + run * 7919 : 42, g = rng(seed)
      let C = g.shuffle(range(pts.length)).slice(0, 4).map(i => [pts[i].x, pts[i].y])
      let lab: number[] = []
      for (let it = 0; it < 100; it++) {
        const before = lab.join()
        lab = pts.map(q => argmax(C.map(c => -dist2(q.x, q.y, c[0], c[1]))))
        C = C.map((c, j) => { const m = pts.filter((_, i) => lab[i] === j); return m.length ? [mean(m.map(q => q.x)), mean(m.map(q => q.y))] : c })
        if (lab.join() === before) break // converged
      }
      const inertia = pts.reduce((s, q, i) => s + dist2(q.x, q.y, C[lab[i]][0], C[lab[i]][1]), 0)
      out.push(inertia)
      const ll = lab.slice(), o = out.slice(), rr = run
      rec.f(() => ({ line: 4, note: `Run ${rr + 1} (seed ${seed}): inertia ${fmt(inertia, 2)}.`, vars: { run: rr + 1, seed, inertia: fmt(inertia, 2) }, row: [rr + 1, seed, fmt(inertia, 2)], panels: [{ kind: 'plane', x: e.x, y: e.y, points: pts2scene(pts, (_, i) => ({ c: ll[i] })) }, { kind: 'bars', title: 'Inertia per run', items: o.map((v, k) => ({ label: `run ${k + 1}`, value: v, tone: 'c0', hi: k === rr })) }] }))
    }
    const same = out.every(v => Math.abs(v - out[0]) < 1e-9)
    return { headline: same ? 'Every run identical: results are reproducible' : `Inertia varied from ${fmt(Math.min(...out), 1)} to ${fmt(Math.max(...out), 1)} across runs`, columns: ['run', 'seed', 'inertia'] }
  },
  complexity: { time: 'O(runs · cost(fit))', space: 'O(n)', note: '', model: n => n, sizes: [], gen: () => null },
}
