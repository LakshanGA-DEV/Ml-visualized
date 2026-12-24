// Boosting libraries from the inside: XGBoost, LightGBM, CatBoost and gradient-boosted classification.
import { blobs, linearish, moons, wave } from '../datasets'
import { extent, mean, range, regionGrid, rng, sampleCurve, sigmoid } from '../math'
import { binaryLabels, buildTree, toXY, type TreeNode } from '../models'
import { classLegend, fmt, pts2scene } from '../scene'
import type { Algo, PlanePanel, Pt, TreeNode as VNode, XY } from '../types'
import { leafOf } from './regression'

// ============ XGBoost: exact greedy trees on gradients ============
interface XNode { id: string; G: number; H: number; n: number; thr?: number; gain?: number; l?: XNode; r?: XNode }
export const xgb: Algo = {
  id: 'xgb',
  name: 'XGBoost: gain, λ and γ',
  topics: ['M052'],
  data: 'points',
  params: [
    { key: 'stages', label: 'n_estimators', type: 'range', min: 1, max: 40, step: 1, default: 12 },
    { key: 'lr', label: 'learning_rate (eta)', type: 'range', min: 0.05, max: 1, step: 0.05, default: 0.3 },
    { key: 'depth', label: 'max_depth', type: 'range', min: 1, max: 4, step: 1, default: 2 },
    { key: 'lambda', label: 'reg_lambda (L2)', type: 'range', min: 0, max: 10, step: 0.5, default: 1 },
    { key: 'gamma', label: 'gamma (min gain)', type: 'range', min: 0, max: 20, step: 0.5, default: 0 },
    { key: 'mcw', label: 'min_child_weight', type: 'range', min: 1, max: 10, step: 1, default: 1 },
  ],
  presets: [{ id: 'wave', name: 'Noisy wave', make: s => wave(40, s) }, { id: 'line', name: 'Line with noise', make: s => linearish(40, s, 1, 0, 2) }],
  code: [
    'F = mean(y)',
    'for m in range(n_estimators):',
    '    g = F - y;  h = 1                     # first and second derivative of ½(y-F)²',
    '    for each split: gain = GL²/(HL+λ) + GR²/(HR+λ) - G²/(H+λ)',
    '    grow to max_depth, then prune splits with gain < γ',
    '    leaf value = -G / (H + λ)',
    '    F += learning_rate * leaf value',
  ],
  run(pts: Pt[], p, rec) {
    const e = extent(pts), n = pts.length, lam = +p.lambda, gam = +p.gamma, mcw = +p.mcw, base = mean(pts.map(q => q.y))
    const F = new Array(n).fill(base), trees: XNode[] = []
    const obj = (G: number, H: number) => (H + lam > 0 ? (G * G) / (H + lam) : 0)
    const leaf = (nd: XNode) => (nd.H + lam > 0 ? -nd.G / (nd.H + lam) : 0)
    const candidates = (idx: number[], g: number[]) => {
      const s = idx.slice().sort((a, b) => pts[a].x - pts[b].x), G = s.reduce((t, i) => t + g[i], 0), out: { thr: number; gain: number; k: number }[] = []
      let GL = 0
      for (let k = 0; k < s.length - 1; k++) {
        GL += g[s[k]]
        const a = pts[s[k]].x, b = pts[s[k + 1]].x, HL = k + 1, HR = s.length - HL
        if (a === b || HL < mcw || HR < mcw) continue
        out.push({ thr: (a + b) / 2, gain: obj(GL, HL) + obj(G - GL, HR) - obj(G, s.length), k: k + 1 })
      }
      return { s, out }
    }
    const grow = (idx: number[], g: number[], d: number, id: string): XNode => {
      const nd: XNode = { id, G: idx.reduce((t, i) => t + g[i], 0), H: idx.length, n: idx.length }
      if (d >= +p.depth) return nd
      const { s, out } = candidates(idx, g)
      const best = out.reduce<(typeof out)[number] | null>((a, b) => (!a || b.gain > a.gain ? b : a), null)
      if (!best || best.gain <= 1e-6) return nd
      return { ...nd, thr: best.thr, gain: best.gain, l: grow(s.slice(0, best.k), g, d + 1, `${id}L`), r: grow(s.slice(best.k), g, d + 1, `${id}R`) }
    }
    let cut = 0
    const prune = (nd: XNode): XNode => {
      if (!nd.l || !nd.r) return nd
      const l = prune(nd.l), r = prune(nd.r)
      if (!l.l && !r.l && (nd.gain as number) < gam) { cut++; return { id: nd.id, G: nd.G, H: nd.H, n: nd.n } }
      return { ...nd, l, r }
    }
    const at = (nd: XNode, x: number): XNode => { while (nd.l && nd.r) nd = x < (nd.thr as number) ? nd.l : nd.r; return nd }
    const predict = (x: number) => trees.reduce((s, t) => s + +p.lr * leaf(at(t, x)), base)
    const view = (t: XNode): VNode[] => { const o: VNode[] = []; const w = (nd: XNode, parent?: string, edge?: string) => { o.push({ id: nd.id, parent, edge, label: nd.l ? `x < ${fmt(nd.thr as number, 2)}` : fmt(leaf(nd), 3), sub: nd.l ? `gain ${fmt(nd.gain as number, 2)}` : `G ${fmt(nd.G, 1)}  H ${nd.H}`, tone: nd.l ? 'ink' : 'c2' }); if (nd.l && nd.r) { w(nd.l, nd.id, 'yes'); w(nd.r, nd.id, 'no') } }; w(t); return o }
    const mse = () => mean(pts.map((q, i) => (q.y - F[i]) ** 2)), hist: XY[] = [[0, mse()]]
    rec.f(() => ({ line: 1, note: `Start from the mean of y, ${fmt(base)}. Loss (MSE) ${fmt(hist[0][1])}.`, vars: { F0: fmt(base) }, panels: [{ kind: 'plane', x: e.x, y: e.y, lines: [{ x1: e.x[0], y1: base, x2: e.x[1], y2: base, tone: 'accent', w: 2.5 }], points: pts2scene(pts, () => ({ c: -1, tone: 'c0' })) }] }))
    for (let m = 0; m < +p.stages; m++) {
      const g = pts.map((q, i) => F[i] - q.y), all = range(n), cand = candidates(all, g).out
      cut = 0
      const full = grow(all, g, 0, 'r'), t = prune(full), dropped = cut
      if (m < 3 && cand.length) {
        const top = cand.reduce((a, b) => (b.gain > a.gain ? b : a)), gMax = Math.max(top.gain, gam) * 1.1 || 1
        rec.f(() => ({ line: 4, note: `Tree ${m + 1}: try all ${cand.length} thresholds at the root. The best is x < ${fmt(top.thr, 2)} with gain ${fmt(top.gain, 2)}.`, vars: { m: m + 1, 'best threshold': fmt(top.thr, 2), gain: fmt(top.gain, 2) }, panels: [{ kind: 'plane', title: 'Gain of every root split', x: e.x, y: [0, gMax], xLabel: 'threshold', yLabel: 'gain', legend: [{ tone: 'cyan', label: 'gain' }, { tone: 'bad', label: 'γ' }], lines: [{ x1: e.x[0], y1: gam, x2: e.x[1], y2: gam, tone: 'bad', dash: true }, { x1: top.thr, y1: 0, x2: top.thr, y2: top.gain, tone: 'accent', w: 2 }], paths: [{ pts: cand.map(c => [c.thr, c.gain] as XY), tone: 'cyan', w: 2 }] }, { kind: 'plane', title: 'Negative gradients (residuals)', x: e.x, y: extent(g.map((v, i) => ({ x: pts[i].x, y: -v }))).y, points: g.map((v, i) => ({ x: pts[i].x, y: -v, tone: 'c1', r: 3 })), lines: [{ x1: top.thr, y1: -1e6, x2: top.thr, y2: 1e6, tone: 'accent', w: 2 }] }] }))
      }
      trees.push(t)
      for (let i = 0; i < n; i++) F[i] += +p.lr * leaf(at(t, pts[i].x))
      const L = mse(); hist.push([m + 1, L])
      const h = hist.slice(), leaves = view(t).filter(v => v.tone === 'c2').length
      if (m < 10 || m % 4 === 0 || m === +p.stages - 1) rec.f(() => ({ line: dropped ? 5 : 7, note: `Tree ${m + 1} has ${leaves} ${leaves === 1 ? 'leaf' : 'leaves'}${dropped ? ` after γ pruned ${dropped} split(s)` : ''}. Each leaf shows -G/(H+λ). Loss is now ${fmt(L)}.`, vars: { m: m + 1, leaves, pruned: dropped, MSE: fmt(L) }, row: [m + 1, leaves, dropped, fmt(L)], panels: [{ kind: 'plane', title: 'Prediction F(x)', x: e.x, y: e.y, paths: [{ pts: sampleCurve(e.x, predict, 160), tone: 'accent', w: 2.5 }], points: pts2scene(pts, () => ({ c: -1, tone: 'c0' })) }, { kind: 'tree', title: `Tree ${m + 1}`, nodes: view(t) }, { kind: 'plane', title: 'Training loss', x: [0, +p.stages], y: [0, h[0][1] * 1.05 || 1], xLabel: 'trees', yLabel: 'MSE', paths: [{ pts: h, tone: 'accent', w: 2 }] }] }))
    }
    return { headline: `${p.stages} trees, training MSE ${fmt(mse())}`, metrics: { MSE: fmt(mse(), 4), trees: +p.stages }, columns: ['tree', 'leaves', 'pruned', 'MSE'] }
  },
  complexity: { time: 'O(trees · depth · n) after one sort', space: 'O(n)', note: 'Values are sorted once; each level is then a single scan.', model: n => n, sizes: [200, 400, 800, 1600], gen: (n, s) => wave(n, s) },
}

// ============ LightGBM: histograms and leaf-wise growth ============
interface LLeaf { idx: number[]; depth: number; id: string; parent?: string; edge?: string; best: { thr: number; gain: number } | null }
export const lgbm: Algo = {
  id: 'lgbm',
  name: 'LightGBM: histograms and leaf-wise growth',
  topics: ['M053'],
  data: 'points',
  params: [
    { key: 'growth', label: 'Growth', type: 'select', default: 'leaf', options: [{ value: 'leaf', label: 'Leaf-wise (LightGBM)' }, { value: 'level', label: 'Level-wise (classic)' }] },
    { key: 'leaves', label: 'num_leaves', type: 'range', min: 2, max: 16, step: 1, default: 7 },
    { key: 'bins', label: 'max_bin', type: 'range', min: 3, max: 64, step: 1, default: 16 },
    { key: 'minLeaf', label: 'min_data_in_leaf', type: 'range', min: 1, max: 10, step: 1, default: 2 },
  ],
  presets: [{ id: 'step', name: 'Flat, then a sharp wiggle', make: s => { const g = rng(s); return range(60).map(i => { const x = i / 10; return { x, y: +((x < 3.5 ? 0 : 3 * Math.sin(3 * x)) + g.normal() * 0.35).toFixed(2) } }) } }, { id: 'wave', name: 'Noisy wave', make: s => wave(50, s) }],
  code: [
    'edges = split x into at most max_bin bins          # once, before training',
    'for each leaf: hist[bin] = (sum of residuals, count)',
    '    best split = best bin edge by drop in squared error',
    'while leaves < num_leaves:',
    '    leaf-wise:  split the leaf with the largest drop anywhere',
    '    level-wise: split leaves level by level, left to right',
  ],
  run(pts0: Pt[], p, rec) {
    const pts = pts0.slice().sort((a, b) => a.x - b.x), n = pts.length, e = extent(pts), minLeaf = +p.minLeaf
    const uniq = Array.from(new Set(pts.map(q => q.x))), B = Math.min(+p.bins, uniq.length)
    // every distinct value gets a bin when they fit; otherwise bins hold about the same number of points
    const edges = B === uniq.length ? range(B - 1).map(i => (uniq[i] + uniq[i + 1]) / 2)
      : Array.from(new Set(range(B - 1).map(i => { const k = Math.round(((i + 1) * n) / B); return (pts[k - 1].x + pts[Math.min(n - 1, k)].x) / 2 })))
    const sse = (idx: number[]) => { const m = mean(idx.map(i => pts[i].y)); return idx.reduce((s, i) => s + (pts[i].y - m) ** 2, 0) }
    const split = (idx: number[]) => {
      const S = idx.reduce((s, i) => s + pts[i].y, 0), N = idx.length
      let best: { thr: number; gain: number } | null = null
      for (const thr of edges) {
        let SL = 0, NL = 0
        for (const i of idx) if (pts[i].x <= thr) { SL += pts[i].y; NL++ }
        if (NL < minLeaf || N - NL < minLeaf) continue
        const gain = (SL * SL) / NL + ((S - SL) ** 2) / (N - NL) - (S * S) / N
        if (gain > 1e-9 && (!best || gain > best.gain + 1e-12)) best = { thr, gain }
      }
      return best
    }
    const grow = (mode: string, on: boolean) => {
      let leaves: LLeaf[] = [{ idx: range(n), depth: 0, id: 'r', best: split(range(n)) }]
      const inner: VNode[] = [], curve: XY[] = [[1, sse(range(n))]]
      const nodes = (hi?: string): VNode[] => [...inner.map(v => ({ ...v, active: v.id === hi })), ...leaves.map(l => ({ id: l.id, parent: l.parent, edge: l.edge, label: fmt(mean(l.idx.map(i => pts[i].y)), 2), sub: `n=${l.idx.length}`, tone: 'c2' as const }))].sort((a, b) => a.id.length - b.id.length || (a.id < b.id ? -1 : 1))
      const fit = (): XY[] => leaves.slice().sort((a, b) => pts[a.idx[0]].x - pts[b.idx[0]].x).flatMap((l, k, L) => { const v = mean(l.idx.map(i => pts[i].y)), a = k ? (pts[L[k - 1].idx[L[k - 1].idx.length - 1]].x + pts[l.idx[0]].x) / 2 : e.x[0], b = k < L.length - 1 ? (pts[l.idx[l.idx.length - 1]].x + pts[L[k + 1].idx[0]].x) / 2 : e.x[1]; return [[a, v], [b, v]] as XY[] })
      const scene = (hi?: string): (PlanePanel | { kind: 'tree'; nodes: VNode[] })[] => [{ kind: 'plane', x: e.x, y: e.y, lines: edges.length <= 40 ? edges.map(t => ({ x1: t, y1: e.y[0], x2: t, y2: e.y[1], tone: 'muted' as const, w: 0.8, o: 0.35 })) : [], paths: [{ pts: fit(), tone: 'accent', w: 2.5 }], points: pts2scene(pts, () => ({ c: -1, tone: 'c0' })) }, { kind: 'tree', nodes: nodes(hi) }]
      if (on) {
        const h = range(edges.length + 1).map(b => pts.filter(q => (b === 0 || q.x > edges[b - 1]) && (b === edges.length || q.x <= edges[b])))
        rec.f(() => ({ line: 1, note: `${n} points fall into ${edges.length + 1} bins (thin vertical lines). Only ${edges.length} thresholds have to be tested instead of ${uniq.length - 1}.`, vars: { bins: edges.length + 1, thresholds: edges.length }, panels: scene() }))
        rec.f(() => ({ line: 2, note: 'Each bin stores only a sum and a count. Finding a split means scanning these bars, not the raw rows.', panels: [{ kind: 'bars', title: 'Sum of y per bin', items: h.slice(0, 24).map((q, b) => ({ label: `bin ${b} (${q.length})`, value: q.reduce((s, v) => s + v.y, 0), tone: 'cyan' })) }] }))
      }
      while (leaves.length < +p.leaves) {
        const open = leaves.filter(l => l.best)
        if (!open.length) break
        const pick = mode === 'leaf' ? open.reduce((a, b) => ((b.best as { gain: number }).gain > (a.best as { gain: number }).gain ? b : a)) : open.reduce((a, b) => (b.depth < a.depth || (b.depth === a.depth && b.id < a.id) ? b : a))
        const { thr, gain } = pick.best as { thr: number; gain: number }
        const L = pick.idx.filter(i => pts[i].x <= thr), R = pick.idx.filter(i => pts[i].x > thr)
        inner.push({ id: pick.id, parent: pick.parent, edge: pick.edge, label: `x ≤ ${fmt(thr, 2)}`, sub: `drop ${fmt(gain, 1)}`, tone: 'ink' })
        leaves = [...leaves.filter(l => l !== pick), { idx: L, depth: pick.depth + 1, id: `${pick.id}L`, parent: pick.id, edge: 'yes', best: split(L) }, { idx: R, depth: pick.depth + 1, id: `${pick.id}R`, parent: pick.id, edge: 'no', best: split(R) }]
        const total = leaves.reduce((s, l) => s + sse(l.idx), 0), k = leaves.length
        curve.push([k, total])
        if (on) rec.f(() => ({ line: mode === 'leaf' ? 5 : 6, note: `Split ${k - 1}: ${mode === 'leaf' ? 'the leaf with the largest drop' : `the next leaf on level ${pick.depth}`} is cut at x ≤ ${fmt(thr, 2)}. Squared error falls by ${fmt(gain, 2)} to ${fmt(total, 2)}.`, vars: { leaves: k, depth: pick.depth + 1, drop: fmt(gain, 2), SSE: fmt(total, 2) }, row: [k, fmt(thr, 2), pick.depth + 1, fmt(gain, 2), fmt(total, 2)], panels: scene(pick.id) }))
      }
      return { curve, sse: curve[curve.length - 1][1], leaves: leaves.length, depth: Math.max(...leaves.map(l => l.depth)) }
    }
    const mine = grow(String(p.growth), true), other = grow(p.growth === 'leaf' ? 'level' : 'leaf', false)
    const [lf, lv] = p.growth === 'leaf' ? [mine, other] : [other, mine]
    rec.f(() => ({ line: 4, note: `With ${mine.leaves} leaves, leaf-wise growth reaches squared error ${fmt(lf.sse, 2)} and level-wise ${fmt(lv.sse, 2)}. ${lf.depth > lv.depth ? `The leaf-wise tree is deeper (${lf.depth} levels against ${lv.depth}), so limit num_leaves on small data.` : 'Leaf-wise trees can grow long branches, so limit num_leaves on small data.'}`, vars: { 'leaf-wise': fmt(lf.sse, 2), 'level-wise': fmt(lv.sse, 2) }, panels: [{ kind: 'plane', title: 'Squared error for the same number of leaves', x: [1, Math.max(2, +p.leaves)], y: [0, (mine.curve[0][1] || 1) * 1.05], xLabel: 'leaves', yLabel: 'squared error', legend: [{ tone: 'accent', label: 'leaf-wise' }, { tone: 'c0', label: 'level-wise' }], paths: [{ pts: lv.curve, tone: 'c0', w: 2 }, { pts: lf.curve, tone: 'accent', w: 2.5 }] }] }))
    return { headline: `${mine.leaves} leaves, squared error ${fmt(mine.sse, 2)}`, metrics: { 'leaf-wise SSE': fmt(lf.sse), 'level-wise SSE': fmt(lv.sse), depth: mine.depth }, columns: ['leaves', 'threshold', 'depth', 'drop', 'SSE'] }
  },
  complexity: { time: 'O(n) per level to fill histograms, O(bins) per split search', space: 'O(leaves · bins)', note: 'Bins replace sorted values, so cost per split no longer depends on n.', model: n => n, sizes: [200, 400, 800, 1600], gen: (n, s) => wave(n, s) },
}

// ============ CatBoost: ordered target statistics ============
export const catts: Algo = {
  id: 'catts',
  name: 'CatBoost: ordered target encoding',
  topics: ['M053', 'M018'],
  data: 'none',
  params: [
    { key: 'cats', label: 'Category column', type: 'text', default: 'red, blue, red, green, blue, red, blue, red' },
    { key: 'ys', label: 'Target (0 or 1)', type: 'text', default: '1, 0, 1, 1, 0, 0, 1, 1' },
    { key: 'prior', label: 'Prior', type: 'range', min: 0, max: 1, step: 0.05, default: 0.5 },
  ],
  presets: [{ id: 'c', name: 'Eight rows, already shuffled', make: () => null }],
  code: [
    'rows = random permutation of the data',
    'for each row, in order:',
    '    use only EARLIER rows with the same category',
    '    ordered[i] = (sum of their y + prior) / (their count + 1)',
    'greedy[i] = mean(y) over ALL rows of the category    # leaks y[i] itself',
  ],
  run(_d, p, rec) {
    const c = String(p.cats).split(',').map(s => s.trim()).filter(Boolean).slice(0, 20), yv = (String(p.ys).match(/[01]/g) ?? []).map(Number), n = Math.min(c.length, yv.length)
    if (!n) { rec.f(() => ({ line: 1, note: 'Type at least one category and one 0/1 target.', panels: [] })); return { headline: 'Add a category column and a 0/1 target' } }
    const greedy = range(n).map(i => mean(range(n).filter(j => c[j] === c[i]).map(j => yv[j]))), ord: number[] = []
    const tbl = (k: number, hi: number[]) => ({ kind: 'table' as const, columns: ['row', 'category', 'y', 'ordered', 'greedy (leaks)'], rows: range(n).map(i => [i, c[i], yv[i], i < k ? +fmt(ord[i]) : '', +fmt(greedy[i])]), hiRows: hi })
    rec.f(() => ({ line: 1, note: `${n} rows in random order. We want one number per category value, built from y without cheating.`, panels: [tbl(0, [])] }))
    for (let i = 0; i < n; i++) {
      const prev = range(i).filter(j => c[j] === c[i]), s = prev.reduce((a, j) => a + yv[j], 0)
      ord.push((s + +p.prior) / (prev.length + 1))
      const t = tbl(i + 1, [i, ...prev]), v = ord[i]
      rec.f(() => ({ line: 4, note: prev.length ? `Row ${i} is ${c[i]}. Earlier ${c[i]} rows: ${prev.join(', ')} with y sum ${s}. Encoding (${s} + ${p.prior}) / (${prev.length} + 1) = ${fmt(v)}.` : `Row ${i} is the first ${c[i]}, so only the prior is available: ${fmt(v)}.`, vars: { row: i, category: c[i], count: prev.length, sum: s, encoding: fmt(v) }, row: [i, c[i], yv[i], fmt(v), fmt(greedy[i])], panels: [t] }))
    }
    const once = range(n).filter(i => c.slice(0, n).filter(v => v === c[i]).length === 1)
    rec.f(() => ({ line: 5, note: once.length ? `Look at row ${once[0]}: "${c[once[0]]}" appears once, so greedy encoding gives ${greedy[once[0]]}, exactly its own y. A tree could memorise that. The ordered value ${fmt(ord[once[0]])} gives nothing away.` : 'Greedy encoding uses the row\'s own answer in its average. The ordered version never does.', panels: [tbl(n, once)] }))
    return { headline: `Ordered encoding: ${ord.map(v => fmt(v, 2)).join(', ')}`, columns: ['row', 'category', 'y', 'ordered', 'greedy'] }
  },
  complexity: { time: 'O(n)', space: 'O(categories)', note: 'One running sum and count per category.', model: n => n, sizes: [], gen: () => null },
}

// ============ Gradient boosting for classification ============
export const gbclf: Algo = {
  id: 'gbclf',
  name: 'Gradient boosting for classification',
  topics: ['M051'],
  data: 'labeled',
  params: [
    { key: 'stages', label: 'n_estimators', type: 'range', min: 1, max: 60, step: 1, default: 20 },
    { key: 'lr', label: 'learning_rate', type: 'range', min: 0.05, max: 1, step: 0.05, default: 0.3 },
    { key: 'depth', label: 'max_depth', type: 'range', min: 1, max: 4, step: 1, default: 2 },
  ],
  presets: [{ id: 'moons', name: 'Moons', make: s => moons(60, s, 0.18) }, { id: 'blobs', name: 'Two blobs', make: s => blobs(50, 2, s, 1.6) }],
  code: [
    'F = log(p / (1 - p)) with p = mean(y)      # start from the log-odds',
    'for m in range(n_estimators):',
    '    p = sigmoid(F)',
    '    r = y - p                               # negative gradient of log-loss',
    '    tree = regression tree fitted to r',
    '    leaf value = sum(r) / sum(p * (1 - p))  # one Newton step',
    '    F += learning_rate * leaf value',
    'predict: 1 if sigmoid(F) >= 0.5',
  ],
  run(pts: Pt[], p, rec) {
    const X = toXY(pts), { y, note } = binaryLabels(pts), n = X.length, e = extent(pts)
    const p0 = Math.min(1 - 1e-6, Math.max(1e-6, mean(y))), F0 = Math.log(p0 / (1 - p0)), F = new Array(n).fill(F0)
    const trees: { t: TreeNode; v: Map<string, number> }[] = []
    const score = (x: number[]) => trees.reduce((s, q) => s + +p.lr * (q.v.get(leafOf(q.t, x).id) ?? 0), F0)
    const loss = () => -mean(y.map((t, i) => { const q = Math.min(1 - 1e-12, Math.max(1e-12, sigmoid(F[i]))); return t ? Math.log(q) : Math.log(1 - q) }))
    const hist: XY[] = [[0, loss()]]
    rec.f(() => ({ line: 1, note: `The share of class 1 is ${fmt(p0)}, so every point starts with log-odds ${fmt(F0)}.${note}`, vars: { p0: fmt(p0), F0: fmt(F0), loss: fmt(hist[0][1]) }, panels: [{ kind: 'plane', x: e.x, y: e.y, legend: classLegend(2), points: pts2scene(pts, (_, i) => ({ c: y[i] })) }] }))
    for (let m = 0; m < +p.stages; m++) {
      const pr = F.map(sigmoid), r = y.map((t, i) => t - pr[i]), t = buildTree(X, r, { maxDepth: +p.depth, criterion: 'mse' })
      const num = new Map<string, number>(), den = new Map<string, number>(), v = new Map<string, number>()
      X.forEach((x, i) => { const id = leafOf(t, x).id; num.set(id, (num.get(id) ?? 0) + r[i]); den.set(id, (den.get(id) ?? 0) + pr[i] * (1 - pr[i])) })
      num.forEach((a, id) => { const d = den.get(id) as number; v.set(id, d < 1e-150 ? 0 : a / d) })
      trees.push({ t, v })
      X.forEach((x, i) => { F[i] += +p.lr * (v.get(leafOf(t, x).id) as number) })
      const L = loss(), acc = mean(F.map((f, i) => ((f >= 0 ? 1 : 0) === y[i] ? 1 : 0)))
      hist.push([m + 1, L])
      const h = hist.slice()
      if (m < 10 || m % 4 === 0 || m === +p.stages - 1) rec.f(() => ({ line: 4 + (m % 4), note: `Tree ${m + 1} fits the residuals y − p; bigger dots have bigger residuals. Log-loss ${fmt(L)}, accuracy ${fmt(acc * 100, 1)}%.`, vars: { m: m + 1, 'log-loss': fmt(L), accuracy: `${fmt(acc * 100, 1)}%` }, row: [m + 1, v.size, fmt(L), `${fmt(acc * 100, 1)}%`], panels: [{ kind: 'plane', title: 'Decision regions', x: e.x, y: e.y, legend: classLegend(2), region: { ...regionGrid(e.x, e.y, (a, b) => (score([a, b]) >= 0 ? 1 : 0), 30, 22), o: 0.2 }, points: pts2scene(pts, (_, i) => ({ c: y[i], r: 2.5 + 5 * Math.abs(r[i]) })) }, { kind: 'plane', title: 'Log-loss', x: [0, +p.stages], y: [0, h[0][1] * 1.05 || 1], xLabel: 'trees', yLabel: 'log-loss', paths: [{ pts: h, tone: 'accent', w: 2 }] }] }))
    }
    const acc = mean(F.map((f, i) => ((f >= 0 ? 1 : 0) === y[i] ? 1 : 0)))
    rec.f(() => ({ line: 8, note: 'Adding log-odds and squashing the total gives the final probability. Training loss keeps falling, so stop with a validation set.', panels: [] }))
    return { headline: `${p.stages} trees: log-loss ${fmt(loss())}, training accuracy ${fmt(acc * 100, 1)}%`, metrics: { 'log-loss': fmt(loss(), 4), accuracy: `${fmt(acc * 100, 1)}%` }, columns: ['tree', 'leaves', 'log-loss', 'accuracy'] }
  },
  complexity: { time: 'O(M · d · n log n)', space: 'O(M · leaves)', note: 'One small regression tree per stage (per class for more than two classes).', model: n => n * Math.log2(n), sizes: [100, 200, 400, 800], gen: (n, s) => moons(n, s, 0.2) },
}
