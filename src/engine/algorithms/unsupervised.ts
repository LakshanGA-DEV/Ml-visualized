import { blobs, groceries, moons, randomBaskets, ratingsMatrix } from '../datasets'
import { argmax, dist2, extent, mean, r, range, rng } from '../math'
import { kmeansFit } from '../models'
import { classLegend, fmt, pts2scene } from '../scene'
import type { Algo, PlanePanel, PLine, PPoint, Pt, XY } from '../types'

// ============ K-means ============
export const kmeans: Algo = {
  id: 'kmeans',
  name: 'K-means clustering',
  topics: ['M057', 'M004'],
  data: 'points',
  params: [
    { key: 'k', label: 'Clusters k', type: 'range', min: 2, max: 5, step: 1, default: 3 },
    { key: 'init', label: 'Initialisation', type: 'select', default: 'random', options: [{ value: 'random', label: 'Random points' }, { value: 'plus', label: 'k-means++' }] },
    { key: 'maxIter', label: 'Max iterations', type: 'range', min: 1, max: 20, step: 1, default: 10 },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 7 },
  ],
  presets: [
    { id: 'blobs3', name: 'Three blobs', make: s => blobs(45, 3, s, 0.8, false) },
    { id: 'blobs4', name: 'Four tight blobs', make: s => blobs(60, 4, s, 0.5, false) },
    { id: 'moons', name: 'Two moons (k-means struggles)', make: s => moons(60, s).map(p => ({ x: p.x, y: p.y })) },
  ],
  code: [
    'def kmeans(X, k, max_iter):',
    '    C = init_centroids(X, k)          # random or k-means++',
    '    for it in range(max_iter):',
    '        for i, x in enumerate(X):      # assignment step',
    '            labels[i] = argmin_j ||x - C[j]||²',
    '        for j in range(k):             # update step',
    '            C[j] = X[labels == j].mean(axis=0)',
    '        if no centroid moved: break',
    '    return labels, C',
  ],
  run(pts: Pt[], p, rec) {
    const k = Math.min(+p.k, pts.length), g = rng(+p.seed), e = extent(pts)
    let C: XY[] = []
    if (p.init === 'plus') {
      const first = pts[g.int(pts.length)]
      C.push([first.x, first.y])
      while (C.length < k) {
        const d = pts.map(q => Math.min(...C.map(c => dist2(q.x, q.y, c[0], c[1]))))
        let t = g.next() * d.reduce((a, b) => a + b, 0), i = 0
        while (t > d[i] && i < d.length - 1) { t -= d[i]; i++ }
        C.push([pts[i].x, pts[i].y])
      }
    } else C = g.shuffle(range(pts.length)).slice(0, k).map(i => [pts[i].x, pts[i].y])
    const labels = new Array(pts.length).fill(-1)
    const scene = (extra: Partial<PlanePanel>, hi = -1): PlanePanel => ({
      kind: 'plane', x: e.x, y: e.y, legend: classLegend(k, range(k).map(j => `cluster ${j}`)),
      points: [
        ...pts.map((q, i) => ({ x: q.x, y: q.y, c: labels[i], ring: i === hi ? 'accent' as const : undefined, r: i === hi ? 6 : 4 })),
        ...C.map((c, j) => ({ x: c[0], y: c[1], c: j, r: 9, ring: 'ink' as const, label: `C${j}` })),
      ],
      ...extra,
    })
    const inertia = () => pts.reduce((s, q, i) => s + (labels[i] >= 0 ? dist2(q.x, q.y, C[labels[i]][0], C[labels[i]][1]) : 0), 0)
    rec.f(() => ({ line: 2, note: `Picked ${k} starting centroids (${p.init === 'plus' ? 'k-means++ spreads them out' : 'random data points'}).`, vars: { k, C: C.map(c => `(${fmt(c[0], 2)}, ${fmt(c[1], 2)})`).join(' ') }, panels: [scene({})] }))
    let it = 0
    for (; it < +p.maxIter; it++) {
      rec.f(() => ({ line: 3, note: `Iteration ${it + 1} starts.`, vars: { it }, panels: [scene({})] }))
      for (let i = 0; i < pts.length; i++) {
        const d = C.map(c => dist2(pts[i].x, pts[i].y, c[0], c[1]))
        const best = argmax(d.map(v => -v))
        labels[i] = best
        if (it === 0 && i < 18) {
          rec.f(() => ({
            line: 5,
            note: `Point ${i} is nearest to C${best} (squared distance ${fmt(d[best], 2)}).`,
            vars: { i, x: `(${pts[i].x}, ${pts[i].y})`, ...Object.fromEntries(d.map((v, j) => [`d²(C${j})`, fmt(v, 2)])), 'labels[i]': best },
            panels: [scene({ lines: C.map((c, j) => ({ x1: pts[i].x, y1: pts[i].y, x2: c[0], y2: c[1], tone: j === best ? 'accent' : 'muted', dash: j !== best, w: j === best ? 2 : 1 })) }, i)],
          }))
        }
      }
      const I = inertia()
      rec.f(() => ({ line: 5, note: `Every point now belongs to its nearest centroid. Inertia (sum of squared distances) = ${fmt(I, 2)}.`, vars: { inertia: fmt(I, 2) }, panels: [scene({})] }))
      const old = C.map(c => [...c] as XY)
      C = C.map((c, j) => {
        const mem = pts.filter((_, i) => labels[i] === j)
        return mem.length ? [mean(mem.map(q => q.x)), mean(mem.map(q => q.y))] as XY : c
      })
      const moved = Math.max(...C.map((c, j) => Math.hypot(c[0] - old[j][0], c[1] - old[j][1])))
      const I2 = inertia()
      rec.f(() => ({
        line: 7, note: `Each centroid jumps to the mean of its members. Largest move: ${fmt(moved, 3)}.`,
        vars: { it, moved: fmt(moved, 3), inertia: fmt(I2, 2) },
        row: [it + 1, fmt(I2, 2), fmt(moved, 3)],
        panels: [scene({ arrows: old.map((o, j) => ({ x1: o[0], y1: o[1], x2: C[j][0], y2: C[j][1], tone: 'accent' })) })],
      }))
      if (moved < 1e-4) { rec.f(() => ({ line: 8, note: 'No centroid moved, so the algorithm has converged.', panels: [scene({})] })); it++; break }
    }
    rec.f(() => ({ line: 9, note: `Done after ${it} iteration(s).`, panels: [scene({})] }))
    return { headline: `${k} clusters after ${it} iterations, inertia ${fmt(inertia(), 2)}`, metrics: { iterations: it, inertia: fmt(inertia(), 2) }, columns: ['iteration', 'inertia', 'max move'] }
  },
  complexity: { time: 'O(n · k · d · iters)', space: 'O(n + k·d)', note: 'Each iteration measures every point against every centroid.', model: n => n, sizes: [200, 400, 800, 1600, 3200, 6400], gen: (n, s) => blobs(n, 3, s, 0.8, false) },
}

// ============ Hierarchical (agglomerative) ============
export const hierarchical: Algo = {
  id: 'hierarchical',
  name: 'Agglomerative clustering',
  topics: ['M058'],
  data: 'points',
  params: [
    { key: 'linkage', label: 'Linkage', type: 'select', default: 'average', options: [{ value: 'single', label: 'Single (closest pair)' }, { value: 'complete', label: 'Complete (farthest pair)' }, { value: 'average', label: 'Average' }, { value: 'ward', label: 'Ward (variance)' }] },
    { key: 'k', label: 'Cut into k clusters', type: 'range', min: 1, max: 6, step: 1, default: 3 },
  ],
  presets: [
    { id: 'small', name: 'Twelve points, three groups', make: s => blobs(12, 3, s, 0.6, false) },
    { id: 'mid', name: 'Twenty points', make: s => blobs(20, 3, s, 0.9, false) },
  ],
  code: [
    'def agglomerative(X, linkage):',
    '    clusters = [[i] for i in range(len(X))]   # every point alone',
    '    while len(clusters) > 1:',
    '        a, b = closest_pair(clusters, linkage)',
    '        clusters.merge(a, b)                    # record height',
    '    return dendrogram',
  ],
  run(pts: Pt[], p, rec) {
    const P = pts.slice(0, 40), n = P.length, e = extent(P)
    const D = P.map(a => P.map(b => Math.sqrt(dist2(a.x, a.y, b.x, b.y))))
    let clusters: { id: number; m: number[] }[] = P.map((_, i) => ({ id: i, m: [i] }))
    const merges: { a: number; b: number; h: number }[] = []
    const link = (A: number[], B: number[]) => {
      if (p.linkage === 'ward') {
        const all = [...A, ...B]
        const ss = (S: number[]) => { const mx = mean(S.map(i => P[i].x)), my = mean(S.map(i => P[i].y)); return S.reduce((s, i) => s + dist2(P[i].x, P[i].y, mx, my), 0) }
        return Math.sqrt(2 * (ss(all) - ss(A) - ss(B)))
      }
      const ds: number[] = []
      for (const i of A) for (const j of B) ds.push(D[i][j])
      if (p.linkage === 'single') return Math.min(...ds)
      if (p.linkage === 'complete') return Math.max(...ds)
      return mean(ds)
    }
    const k = Math.min(+p.k, n)
    const colorOf = () => { const lab = new Array(n).fill(-1); clusters.forEach((c, ci) => c.m.forEach(i => (lab[i] = clusters.length <= 6 ? ci : -1))); return lab }
    const scene = (hiA: number[] = [], hiB: number[] = []): PlanePanel => {
      const lab = colorOf()
      return { kind: 'plane', x: e.x, y: e.y, points: P.map((q, i) => ({ x: q.x, y: q.y, c: lab[i], r: 5, ring: hiA.includes(i) || hiB.includes(i) ? 'accent' : undefined, label: String(i) })) }
    }
    rec.f(() => ({ line: 2, note: `Start with ${n} clusters, one per point.${pts.length > n ? ` (Only the first ${n} of your ${pts.length} points are used, so the tree stays readable.)` : ''}`, vars: { clusters: n }, panels: [scene(), { kind: 'dendro', leaves: P.map((_, i) => String(i)), merges: [] }] }))
    let nextId = n
    while (clusters.length > 1) {
      let best = [0, 1], bd = Infinity
      for (let a = 0; a < clusters.length; a++) for (let b = a + 1; b < clusters.length; b++) {
        const d = link(clusters[a].m, clusters[b].m)
        if (d < bd) { bd = d; best = [a, b] }
      }
      const A = clusters[best[0]], B = clusters[best[1]]
      merges.push({ a: A.id, b: B.id, h: bd })
      const snapA = [...A.m], snapB = [...B.m], ms = merges.slice(), cnt = clusters.length
      rec.f(() => ({ line: 4, note: `Closest pair under ${p.linkage} linkage: {${snapA.join(',')}} and {${snapB.join(',')}} at distance ${fmt(bd, 2)}.`, vars: { clusters: cnt, height: fmt(bd, 2) }, panels: [scene(snapA, snapB), { kind: 'dendro', leaves: P.map((_, i) => String(i)), merges: ms, active: ms.length - 1 }] }))
      clusters = clusters.filter((_, i) => i !== best[0] && i !== best[1])
      clusters.push({ id: nextId++, m: [...A.m, ...B.m] })
      const ms2 = merges.slice()
      rec.f(() => ({ line: 5, note: `Merged. ${clusters.length} cluster(s) left.`, row: [ms2.length, `{${snapA.join(',')}} + {${snapB.join(',')}}`, fmt(bd, 2)], panels: [scene(), { kind: 'dendro', leaves: P.map((_, i) => String(i)), merges: ms2, active: ms2.length - 1 }] }))
      if (clusters.length === k) {
        rec.f(() => ({ line: 5, note: `Cutting the tree here gives your k = ${k} clusters.`, panels: [scene(), { kind: 'dendro', leaves: P.map((_, i) => String(i)), merges: ms2, cut: bd }] }))
      }
    }
    const cutH = merges.length >= k ? (merges[merges.length - k].h + (merges[merges.length - k + 1]?.h ?? merges[merges.length - k].h)) / 2 : 0
    rec.f(() => ({ line: 6, note: 'Full dendrogram. The dashed line marks the cut for k clusters.', panels: [{ kind: 'dendro', leaves: P.map((_, i) => String(i)), merges, cut: cutH }] }))
    return { headline: `${n - 1} merges; top merge height ${fmt(merges[merges.length - 1]?.h ?? 0, 2)}`, columns: ['merge', 'clusters joined', 'height'] }
  },
  complexity: { time: 'O(n³) naive (O(n² log n) with heaps)', space: 'O(n²) distance matrix', note: 'Every merge rescans all cluster pairs.', model: n => n ** 3, sizes: [20, 30, 40, 60, 80, 100], gen: (n, s) => blobs(n, 3, s, 0.9, false) },
}

// ============ DBSCAN ============
export const dbscan: Algo = {
  id: 'dbscan',
  name: 'DBSCAN',
  topics: ['M059'],
  data: 'points',
  params: [
    { key: 'eps', label: 'eps (radius)', type: 'range', fit: 'radius', min: 0.2, max: 2, step: 0.05, default: 0.65 },
    { key: 'minPts', label: 'min_samples', type: 'range', min: 2, max: 10, step: 1, default: 4 },
  ],
  presets: [
    { id: 'moons', name: 'Two moons', make: s => moons(80, s, 0.06, true).map(p => ({ x: p.x, y: p.y })) },
    { id: 'blobs', name: 'Blobs plus noise', make: s => { const b = blobs(50, 3, s, 0.45, false); const g = rng(s + 3); for (let i = 0; i < 8; i++) b.push({ x: r(g.next() * 8 - 4, 2), y: r(g.next() * 8 - 4, 2) }); return b } },
  ],
  code: [
    'def dbscan(X, eps, min_pts):',
    '    for p in X:',
    '        if visited(p): continue',
    '        N = neighbours(p, eps)',
    '        if len(N) < min_pts: mark p as noise; continue',
    '        start new cluster C with p          # p is a core point',
    '        for q in N:                         # expand the cluster',
    '            if q is core: N += neighbours(q, eps)',
    '            add q to C',
  ],
  run(pts: Pt[], p, rec) {
    const eps = +p.eps, minPts = +p.minPts, n = pts.length, e = extent(pts)
    const nb = (i: number) => range(n).filter(j => dist2(pts[i].x, pts[i].y, pts[j].x, pts[j].y) <= eps * eps)
    const lab = new Array(n).fill(-2) // -2 unvisited, -1 noise
    let C = -1
    const scene = (focus = -1): PlanePanel => ({
      kind: 'plane', x: e.x, y: e.y,
      circles: focus >= 0 ? [{ cx: pts[focus].x, cy: pts[focus].y, r: eps, tone: 'accent', dash: true }] : [],
      points: pts.map((q, i) => ({ x: q.x, y: q.y, c: lab[i] >= 0 ? lab[i] : -1, o: lab[i] === -2 ? 0.35 : 1, tone: lab[i] === -1 ? 'muted' : undefined, ring: i === focus ? 'accent' : undefined, r: i === focus ? 6 : 4 })),
    })
    let frames = 0
    for (let i = 0; i < n; i++) {
      if (lab[i] !== -2) continue
      const N = nb(i)
      if (N.length < minPts) {
        lab[i] = -1
        if (frames++ < 120) rec.f(() => ({ line: 5, note: `Point ${i} has ${N.length} neighbour(s) within eps, fewer than ${minPts}: marked as noise for now.`, vars: { p: i, '|N|': N.length }, panels: [scene(i)] }))
        continue
      }
      C++
      lab[i] = C
      const cc = C
      if (frames++ < 120) rec.f(() => ({ line: 6, note: `Point ${i} is a core point (${N.length} neighbours). Cluster ${cc} starts here.`, vars: { p: i, '|N|': N.length, cluster: cc }, panels: [scene(i)] }))
      const queue = [...N]
      while (queue.length) {
        const q = queue.shift() as number
        if (lab[q] === -1) lab[q] = C
        if (lab[q] !== -2) continue
        lab[q] = C
        const Nq = nb(q)
        if (Nq.length >= minPts) queue.push(...Nq)
        if (frames++ < 160) rec.f(() => ({ line: Nq.length >= minPts ? 8 : 9, note: Nq.length >= minPts ? `Point ${q} is also core, so its neighbours join the queue.` : `Point ${q} is a border point: it joins cluster ${cc} but does not expand it.`, vars: { q, '|N(q)|': Nq.length, queue: queue.length }, panels: [scene(q)] }))
      }
      const size = lab.filter(v => v === cc).length
      rec.f(() => ({ line: 9, note: `Cluster ${cc} is complete with ${size} points.`, row: [cc, size], panels: [scene()] }))
    }
    const noise = lab.filter(v => v === -1).length
    rec.f(() => ({ line: 2, note: `Finished: ${C + 1} cluster(s) and ${noise} noise point(s). Grey points are noise.`, panels: [scene()] }))
    return { headline: `${C + 1} clusters, ${noise} noise points`, metrics: { clusters: C + 1, noise }, columns: ['cluster', 'size'] }
  },
  complexity: { time: 'O(n²) naive, O(n log n) with a spatial index', space: 'O(n)', note: 'Each region query here scans all points.', model: n => n * n, sizes: [200, 400, 800, 1200, 1600], gen: (n, s) => moons(n, s, 0.08) },
}

// ============ Silhouette ============
export const silhouette: Algo = {
  id: 'silhouette',
  name: 'Silhouette score',
  topics: ['M060'],
  data: 'points',
  params: [{ key: 'k', label: 'k for k-means', type: 'range', min: 2, max: 6, step: 1, default: 3 }],
  presets: [{ id: 'blobs', name: 'Three blobs', make: s => blobs(30, 3, s, 0.7, false) }, { id: 'blobs4', name: 'Four blobs', make: s => blobs(32, 4, s, 0.6, false) }],
  code: [
    'labels = KMeans(k).fit_predict(X)',
    'for i, x in enumerate(X):',
    '    a = mean distance to own cluster',
    '    b = min over other clusters of mean distance',
    '    s[i] = (b - a) / max(a, b)',
    'score = mean(s)                         # -1 bad ... +1 great',
  ],
  run(pts: Pt[], p, rec) {
    const k = Math.min(+p.k, pts.length - 1), e = extent(pts)
    const lab = kmeansFit(pts, k).lab
    rec.f(() => ({ line: 1, note: `K-means with k = ${k} gives the labels we will score.`, panels: [{ kind: 'plane', x: e.x, y: e.y, points: pts2scene(pts, (_, i) => ({ c: lab[i] })) }] }))
    const s: number[] = []
    const d = (i: number, j: number) => Math.sqrt(dist2(pts[i].x, pts[i].y, pts[j].x, pts[j].y))
    for (let i = 0; i < pts.length; i++) {
      const own = range(pts.length).filter(j => j !== i && lab[j] === lab[i])
      const a = own.length ? mean(own.map(j => d(i, j))) : 0
      let b = Infinity, bc = -1
      for (let c = 0; c < k; c++) { if (c === lab[i]) continue; const m = range(pts.length).filter(j => lab[j] === c); if (!m.length) continue; const v = mean(m.map(j => d(i, j))); if (v < b) { b = v; bc = c } }
      const si = own.length && Math.max(a, b) > 1e-12 && Number.isFinite(b) ? (b - a) / Math.max(a, b) : 0
      s.push(si)
      const snap = s.slice()
      if (i < 24) rec.f(() => ({
        line: 5, note: `Point ${i}: a = ${fmt(a, 2)} (own cluster), b = ${fmt(b, 2)} (cluster ${bc}), so s = ${fmt(si, 3)}.`,
        vars: { i, a: fmt(a, 3), b: fmt(b, 3), 's[i]': fmt(si, 3) }, row: [i, lab[i], fmt(a, 2), fmt(b, 2), fmt(si, 3)],
        panels: [
          { kind: 'plane', x: e.x, y: e.y, lines: own.map(j => ({ x1: pts[i].x, y1: pts[i].y, x2: pts[j].x, y2: pts[j].y, tone: 'muted' as const, w: 1 })), points: pts2scene(pts, (_, j) => ({ c: lab[j], ring: j === i ? 'accent' : undefined, r: j === i ? 7 : 4 })) },
          { kind: 'bars', title: 'Silhouette per point', domain: [-1, 1], items: snap.map((v, j) => ({ label: String(j), value: v, tone: v < 0 ? 'bad' : 'c0', hi: j === i })) },
        ],
      }))
    }
    const score = mean(s)
    rec.f(() => ({ line: 6, note: `Mean silhouette = ${fmt(score, 3)}. Above 0.5 is a clear structure; near 0 means overlapping clusters.`, vars: { score: fmt(score, 3) }, panels: [{ kind: 'bars', title: 'Silhouette per point', domain: [-1, 1], items: s.map((v, j) => ({ label: String(j), value: v, tone: v < 0 ? 'bad' : 'c0' })) }] }))
    return { headline: `Silhouette score ${fmt(score, 3)} for k = ${k}`, metrics: { silhouette: fmt(score, 3) }, columns: ['i', 'cluster', 'a', 'b', 's'] }
  },
  complexity: { time: 'O(n²)', space: 'O(n)', note: 'Needs all pairwise distances.', model: n => n * n, sizes: [100, 200, 400, 800], gen: (n, s) => blobs(n, 3, s, 0.7, false) },
}

// ============ PCA (power iteration) ============
export const pca: Algo = {
  id: 'pca',
  name: 'PCA by power iteration',
  topics: ['M061'],
  data: 'points',
  params: [{ key: 'iters', label: 'Power iterations', type: 'range', min: 1, max: 15, step: 1, default: 8 }],
  presets: [
    { id: 'corr', name: 'Correlated cloud', make: s => { const g = rng(s); return range(40).map(() => { const t = g.normal() * 2; return { x: r(t + g.normal() * 0.5, 2), y: r(0.7 * t + g.normal() * 0.5 + 1, 2) } }) } },
    { id: 'round', name: 'Round cloud (no direction wins)', make: s => { const g = rng(s); return range(40).map(() => ({ x: r(g.normal(), 2), y: r(g.normal(), 2) })) } },
  ],
  code: [
    'Xc = X - X.mean(axis=0)                 # centre the data',
    'S = Xc.T @ Xc / (n - 1)                 # covariance matrix',
    'v = random unit vector',
    'for t in range(iters):                  # power iteration',
    '    v = S @ v;  v = v / ||v||',
    'λ1 = v @ S @ v                          # variance along PC1',
    'Z = Xc @ v                              # 1-D projection',
  ],
  run(pts: Pt[], p, rec) {
    const mx = mean(pts.map(q => q.x)), my = mean(pts.map(q => q.y)), n = pts.length
    const X = pts.map(q => [q.x - mx, q.y - my])
    const e = extent(X.map(([x, y]) => ({ x, y })), 0.25)
    const span = Math.max(e.x[1] - e.x[0], e.y[1] - e.y[0]) / 2
    const ex: XY = [-span, span], ey: XY = [-span, span]
    const sxx = X.reduce((s, v) => s + v[0] * v[0], 0) / (n - 1), syy = X.reduce((s, v) => s + v[1] * v[1], 0) / (n - 1), sxy = X.reduce((s, v) => s + v[0] * v[1], 0) / (n - 1)
    const base = (extra: Partial<PlanePanel> = {}): PlanePanel => ({ kind: 'plane', x: ex, y: ey, xLabel: 'x − mean', yLabel: 'y − mean', points: X.map(([x, y]) => ({ x, y, c: -1, tone: 'c0' as const })), ...extra })
    rec.f(() => ({ line: 1, note: `Subtract the mean (${fmt(mx, 2)}, ${fmt(my, 2)}) so the cloud sits on the origin.`, vars: { mean: `(${fmt(mx, 2)}, ${fmt(my, 2)})` }, panels: [base()] }))
    rec.f(() => ({ line: 2, note: 'The covariance matrix says how x and y vary together.', vars: { S: `[[${fmt(sxx, 2)}, ${fmt(sxy, 2)}], [${fmt(sxy, 2)}, ${fmt(syy, 2)}]]` }, panels: [base(), { kind: 'heat', title: 'Covariance S', rows: ['x', 'y'], cols: ['x', 'y'], values: [[sxx, sxy], [sxy, syy]], scale: 'div', fmt: 2 }] }))
    let v = [1, 0.15]
    const norm = (a: number[]) => { const l = Math.hypot(a[0], a[1]) || 1; return [a[0] / l, a[1] / l] }
    v = norm(v)
    const vec = (u: number[], tone: 'accent' | 'cyan' = 'accent'): PLine => ({ x1: -u[0] * span * 0.9, y1: -u[1] * span * 0.9, x2: u[0] * span * 0.9, y2: u[1] * span * 0.9, tone, w: 2.5 })
    rec.f(() => ({ line: 3, note: 'Start from an arbitrary direction.', vars: { v: `(${fmt(v[0])}, ${fmt(v[1])})` }, panels: [base({ lines: [vec(v)] })] }))
    for (let t = 0; t < +p.iters; t++) {
      const w = [sxx * v[0] + sxy * v[1], sxy * v[0] + syy * v[1]]
      const lam = Math.hypot(w[0], w[1])
      const prev = v
      v = norm(w)
      const ang = Math.acos(Math.min(1, Math.abs(prev[0] * v[0] + prev[1] * v[1]))) * 180 / Math.PI
      const vv = v
      rec.f(() => ({ line: 5, note: `Multiplying by S pulls v toward the direction of most variance (turned ${fmt(ang, 2)}°).`, vars: { t, v: `(${fmt(vv[0])}, ${fmt(vv[1])})`, '||Sv||': fmt(lam, 3) }, row: [t + 1, fmt(vv[0]), fmt(vv[1]), fmt(ang, 3)], panels: [base({ lines: [{ ...vec(prev), tone: 'muted', dash: true, w: 1.5 }, vec(vv)] })] }))
    }
    const l1 = v[0] * (sxx * v[0] + sxy * v[1]) + v[1] * (sxy * v[0] + syy * v[1])
    const tot = sxx + syy || 1e-12
    const v2 = [-v[1], v[0]]
    rec.f(() => ({ line: 6, note: `PC1 explains ${fmt((100 * l1) / tot, 1)}% of the variance. PC2 is perpendicular and holds the rest.`, vars: { 'λ1': fmt(l1, 3), 'λ2': fmt(tot - l1, 3), explained: `${fmt((100 * l1) / tot, 1)}%` }, panels: [base({ lines: [vec(v), vec(v2, 'cyan')] }), { kind: 'bars', title: 'Explained variance ratio', domain: [0, 1], items: [{ label: 'PC1', value: l1 / tot, tone: 'accent' }, { label: 'PC2', value: (tot - l1) / tot, tone: 'cyan' }] }] }))
    const Z = X.map(q => q[0] * v[0] + q[1] * v[1])
    rec.f(() => ({ line: 7, note: 'Projecting onto PC1 squashes 2-D points onto a line while keeping the most spread.', panels: [base({ lines: [vec(v), ...X.map((q, i) => ({ x1: q[0], y1: q[1], x2: Z[i] * v[0], y2: Z[i] * v[1], tone: 'muted' as const, w: 1, dash: true }))], points: [...X.map(([x, y]) => ({ x, y, c: -1, tone: 'c0' as const, o: 0.4 })), ...Z.map(z => ({ x: z * v[0], y: z * v[1], c: -1, tone: 'accent' as const, r: 3.5 }))] })] }))
    return { headline: `PC1 = (${fmt(v[0])}, ${fmt(v[1])}) explains ${fmt((100 * l1) / tot, 1)}% of variance`, metrics: { 'PC1 variance': fmt(l1, 3), explained: `${fmt((100 * l1) / tot, 1)}%` }, columns: ['iteration', 'v.x', 'v.y', 'turn °'] }
  },
  complexity: { time: 'O(n·d² + d³)', space: 'O(d²)', note: 'Building the covariance is linear in n; the eigen-step depends only on d.', model: n => n, sizes: [500, 1000, 2000, 4000, 8000], gen: (n, s) => blobs(n, 2, s, 1, false) },
}

// ============ Isolation forest ============
interface INode { size: number; f?: number; t?: number; l?: INode; r?: INode }
/** Expected depth of an unsuccessful search in a random tree of m points; the constant isolation forest divides by. */
const cn = (m: number) => (m <= 1 ? 0 : m === 2 ? 1 : 2 * (Math.log(m - 1) + 0.5772156649015329) - (2 * (m - 1)) / m)

export const iforest: Algo = {
  id: 'iforest',
  name: 'Isolation forest',
  topics: ['M063', 'M020'],
  data: 'points',
  params: [
    { key: 'trees', label: 'Trees', type: 'range', min: 10, max: 300, step: 10, default: 100 },
    { key: 'target', label: 'Point to isolate (index)', type: 'range', fit: 'index', min: 0, max: 44, step: 1, default: 0 },
    { key: 'share', label: 'Share to flag (contamination)', type: 'range', min: 0.02, max: 0.3, step: 0.01, default: 0.1 },
    { key: 'seed', label: 'Seed', type: 'range', min: 1, max: 99, step: 1, default: 3 },
  ],
  presets: [{ id: 'blob', name: 'One blob with outliers', make: s => { const b = blobs(40, 1, s, 0.8, false).map(q => ({ x: r(q.x - 3, 2), y: q.y })); const g = rng(s + 1); b.unshift({ x: 3.2, y: 2.6 }, { x: -2.5, y: 3.4 }); for (let i = 0; i < 3; i++) b.push({ x: r(g.next() * 6 - 3, 2), y: r(g.next() * 6 - 3, 2) }); return b } }],
  code: [
    'def grow(data, depth):                      # one tree per random subsample',
    '    if len(data) <= 1 or depth == limit: return Leaf(len(data))',
    '    f = random feature;  t = random value between min and max of data[f]',
    '    return Node(f, t, grow(data[f] < t), grow(data[f] >= t))',
    'h(x) = cuts on the way to the leaf of x + c(leaf size)',
    'score(x) = 2 ** (-mean(h(x) over trees) / c(sample size))   # near 1 = anomaly',
  ],
  run(pts: Pt[], p, rec) {
    const g = rng(+p.seed), n = pts.length, e = extent(pts, 0.05)
    const target = Math.min(+p.target, n - 1), psi = Math.min(256, n), limit = Math.max(1, Math.ceil(Math.log2(Math.max(2, psi))))
    const val = (i: number, f: number) => (f === 0 ? pts[i].x : pts[i].y)
    const grow = (idx: number[], depth: number): INode => {
      if (idx.length <= 1 || depth >= limit) return { size: idx.length }
      const usable = [0, 1].map(f => { let lo = Infinity, hi = -Infinity; for (const i of idx) { lo = Math.min(lo, val(i, f)); hi = Math.max(hi, val(i, f)) } return [lo, hi] })
      const fs = [0, 1].filter(f => usable[f][1] - usable[f][0] > 1e-12)
      if (!fs.length) return { size: idx.length }
      const f = fs[g.int(fs.length)], t = usable[f][0] + g.next() * (usable[f][1] - usable[f][0])
      const l = idx.filter(i => val(i, f) < t), rr = idx.filter(i => val(i, f) >= t)
      return { size: idx.length, f, t, l: grow(l, depth + 1), r: grow(rr, depth + 1) }
    }
    const forest = range(+p.trees).map(() => grow(psi < n ? g.shuffle(range(n)).slice(0, psi) : range(n), 0))
    const depthOf = (tree: INode, i: number) => { let nd = tree, d = 0; while (nd.l && nd.r) { nd = val(i, nd.f as number) < (nd.t as number) ? nd.l : nd.r; d++ } return d + cn(nd.size) }

    const dots = (hi: number) => pts2scene(pts, (_, j) => ({ c: -1, tone: j === hi ? 'accent' as const : 'c0' as const, r: j === hi ? 7 : 4 }))
    rec.f(() => ({ line: 1, note: `Watch the first of ${p.trees} random trees isolate point ${target}. Outliers need only a few cuts. Trees stop growing at depth ${limit}.`, vars: { trees: +p.trees, limit }, panels: [{ kind: 'plane', x: e.x, y: e.y, points: dots(target) }] }))
    let nd = forest[0], depth = 0, box = { x1: e.x[0], x2: e.x[1], y1: e.y[0], y2: e.y[1] }
    const boxes: (typeof box)[] = []
    while (nd.l && nd.r) {
      const f = nd.f as number, t = nd.t as number, left = val(target, f) < t
      box = f === 0 ? (left ? { ...box, x2: t } : { ...box, x1: t }) : left ? { ...box, y2: t } : { ...box, y1: t }
      nd = left ? nd.l : nd.r; depth++
      boxes.push(box)
      const bs = boxes.slice(), d = depth, m = nd.size
      rec.f(() => ({ line: 4, note: `Cut ${d}: ${f === 0 ? 'x' : 'y'} at ${fmt(t, 2)}. ${m} point(s) remain on the side of point ${target}.`, vars: { depth: d, remaining: m, feature: f === 0 ? 'x' : 'y', t: fmt(t, 2) }, panels: [{ kind: 'plane', x: e.x, y: e.y, rects: bs.map((b, k) => ({ ...b, tone: k === bs.length - 1 ? 'accent' as const : 'muted' as const, dash: k !== bs.length - 1 })), points: dots(target) }] }))
    }
    const h0 = depthOf(forest[0], target)
    rec.f(() => ({ line: 5, note: `${depth} cuts${nd.size > 1 ? `, plus c(${nd.size}) = ${fmt(cn(nd.size), 2)} for the ${nd.size} points still together,` : ''} give h = ${fmt(h0, 2)} in this tree. A typical point needs about c(${psi}) = ${fmt(cn(psi), 2)}.`, vars: { h: fmt(h0, 2), 'c(n)': fmt(cn(psi), 2) }, panels: [] }))
    const scores = range(n).map(i => 2 ** (-mean(forest.map(t => depthOf(t, i))) / (cn(psi) || 1)))
    const order = range(n).sort((a, b) => scores[b] - scores[a]), flags = new Set(order.slice(0, Math.max(1, Math.round(n * +p.share))))
    order.slice(0, 5).forEach((i, k) => rec.f(() => ({ line: 6, note: `Rank ${k + 1}: point ${i} has mean depth ${fmt(mean(forest.map(t => depthOf(t, i))), 2)} over ${p.trees} trees, so its score is ${fmt(scores[i], 3)}.`, vars: { point: i, score: fmt(scores[i], 3) }, row: [k + 1, i, fmt(mean(forest.map(t => depthOf(t, i))), 2), fmt(scores[i], 3)], panels: [{ kind: 'plane', x: e.x, y: e.y, points: dots(i) }] })))
    const pp: PPoint[] = pts.map((q, i) => ({ x: q.x, y: q.y, c: -1, tone: flags.has(i) ? 'bad' : 'c0', r: 3 + scores[i] * 8, label: flags.has(i) ? fmt(scores[i], 2) : undefined }))
    rec.f(() => ({ line: 6, note: `Bigger dots have higher scores. The top ${fmt(+p.share * 100, 0)}% (${flags.size} points, red) are flagged.`, panels: [{ kind: 'plane', x: e.x, y: e.y, points: pp }, { kind: 'bars', title: 'Highest anomaly scores', domain: [0, 1], items: order.slice(0, 12).map(i => ({ label: `#${i}`, value: scores[i], tone: flags.has(i) ? 'bad' : 'c0' })) }] }))
    return { headline: `Most anomalous: point #${order[0]} (score ${fmt(scores[order[0]], 3)})`, metrics: { flagged: flags.size, 'top score': fmt(scores[order[0]], 3) }, columns: ['rank', 'point', 'mean depth', 'score'] }
  },
  complexity: { time: 'O(t · ψ log ψ) to build, O(t log ψ) per score', space: 'O(t · ψ)', note: 'ψ is the subsample size (at most 256), so building barely grows with n; scoring is linear in n.', model: n => n, sizes: [400, 800, 1600, 3200], gen: (n, s) => blobs(n, 1, s, 1, false) },
}

// ============ Apriori ============
export const apriori: Algo = {
  id: 'apriori',
  name: 'Apriori association rules',
  topics: ['M064'],
  data: 'transactions',
  params: [
    { key: 'minSup', label: 'min_support', type: 'range', min: 0.1, max: 0.7, step: 0.05, default: 0.3 },
    { key: 'minConf', label: 'min_confidence', type: 'range', min: 0.3, max: 1, step: 0.05, default: 0.6 },
  ],
  presets: [{ id: 'groceries', name: 'Classic baskets', make: () => groceries() }, { id: 'kitchen', name: 'Indian kitchen baskets', make: s => randomBaskets(14, s) }],
  code: [
    'L1 = {items with support >= min_sup}',
    'k = 2',
    'while L(k-1) not empty:',
    '    C = join L(k-1) with itself       # candidates of size k',
    '    prune C whose subsets are not frequent',
    '    L(k) = {c in C : support(c) >= min_sup}',
    '    k += 1',
    'rules: A -> B with conf = sup(A∪B)/sup(A), lift = conf/sup(B)',
  ],
  run(tx: string[][], p, rec) {
    const minSup = +p.minSup - 1e-9, minConf = +p.minConf - 1e-9, N = tx.length // tolerance: 0.3 must count as 0.3
    const sup = (s: string[]) => tx.filter(t => s.every(i => t.includes(i))).length / N
    const items = Array.from(new Set(tx.flat())).sort()
    const tbl = (rows: [string, number][], title: string) => ({ kind: 'table' as const, title, columns: ['itemset', 'support', 'kept'], rows: rows.map(([s, v]) => [s, fmt(v, 2), v >= minSup ? 'yes' : 'no']) })
    const c1: [string, number][] = items.map(i => [i, sup([i])])
    let L: string[][] = items.filter(i => sup([i]) >= minSup).map(i => [i])
    rec.f(() => ({ line: 1, note: `Count each single item. ${L.length} of ${items.length} reach support ${p.minSup}.`, vars: { N, '|L1|': L.length }, row: [1, c1.length, L.length], panels: [tbl(c1, 'Size-1 candidates')] }))
    const all: string[][] = [...L]
    let k = 2
    while (L.length) {
      const key = (s: string[]) => s.join('|')
      const prev = new Set(L.map(key))
      const C = new Map<string, string[]>()
      for (let a = 0; a < L.length; a++) for (let b = a + 1; b < L.length; b++) {
        const u = Array.from(new Set([...L[a], ...L[b]])).sort()
        if (u.length !== k) continue
        const ok = u.every((_, drop) => prev.has(key(u.filter((__, j) => j !== drop))))
        if (ok) C.set(key(u), u)
      }
      const cand: [string, number][] = Array.from(C.values()).map(c => [c.join(', '), sup(c)])
      const next = Array.from(C.values()).filter(c => sup(c) >= minSup)
      const kk = k
      if (cand.length) rec.f(() => ({ line: 6, note: `Size ${kk}: ${cand.length} candidate(s) after pruning, ${next.length} frequent.`, vars: { k: kk, candidates: cand.length, frequent: next.length }, row: [kk, cand.length, next.length], panels: [tbl(cand, `Size-${kk} candidates`)] }))
      all.push(...next)
      L = next
      k++
    }
    const rules: (string | number)[][] = []
    for (const s of all.filter(x => x.length > 1)) {
      const ss = sup(s)
      for (let mask = 1; mask < (1 << s.length) - 1; mask++) {
        const A = s.filter((_, i) => mask & (1 << i)), B = s.filter((_, i) => !(mask & (1 << i)))
        const conf = ss / sup(A)
        if (conf >= minConf) rules.push([`${A.join(', ')} → ${B.join(', ')}`, fmt(ss, 2), fmt(conf, 2), fmt(conf / sup(B), 2)])
      }
    }
    rules.sort((a, b) => +b[3] - +a[3])
    rec.f(() => ({ line: 8, note: `${rules.length} rule(s) pass confidence ${p.minConf}. Lift above 1 means the items appear together more than chance.`, panels: [{ kind: 'table', title: 'Rules (sorted by lift)', columns: ['rule', 'support', 'confidence', 'lift'], rows: rules.slice(0, 14) }] }))
    return { headline: `${all.length} frequent itemsets, ${rules.length} rules`, metrics: { itemsets: all.length, rules: rules.length }, columns: ['k', 'candidates', 'frequent'] }
  },
  complexity: { time: 'O(2^m) worst case over m items; each pass scans all N baskets', space: 'O(#candidates)', note: 'The apriori pruning rule keeps the candidate set small in practice.', model: n => n, sizes: [200, 400, 800, 1600], gen: (n, s) => randomBaskets(n, s) },
}

// ============ Matrix factorisation ============
export const matfact: Algo = {
  id: 'matfact',
  name: 'Matrix factorisation (SGD)',
  topics: ['M065'],
  data: 'ratings',
  params: [
    { key: 'rank', label: 'Latent factors', type: 'range', min: 1, max: 4, step: 1, default: 2 },
    { key: 'lr', label: 'Learning rate', type: 'range', min: 0.005, max: 0.08, step: 0.005, default: 0.03 },
    { key: 'epochs', label: 'Epochs', type: 'range', min: 10, max: 300, step: 10, default: 150 },
    { key: 'reg', label: 'L2 penalty', type: 'range', min: 0, max: 0.2, step: 0.01, default: 0.02 },
  ],
  presets: [{ id: 'ratings', name: '6 users × 7 movies', make: s => ratingsMatrix(s) }],
  code: [
    'P = small_random(n_users, r);  Q = small_random(n_items, r)',
    'for epoch in range(epochs):',
    '    for (u, i, r_ui) in observed ratings:',
    '        e = r_ui - P[u] @ Q[i]',
    '        P[u] += lr * (e * Q[i] - reg * P[u])',
    '        Q[i] += lr * (e * P[u] - reg * Q[i])',
    'R_hat = P @ Q.T                         # fills the blanks',
  ],
  run(R: (number | null)[][], p, rec) {
    const g = rng(5), U = R.length, I = R[0]?.length ?? 0, k = +p.rank, lr = +p.lr, reg = +p.reg
    const P = range(U).map(() => range(k).map(() => g.next() * 0.5 + 0.5))
    const Q = range(I).map(() => range(k).map(() => g.next() * 0.5 + 0.5))
    const obs: [number, number, number][] = []
    R.forEach((row, u) => row.forEach((v, i) => { if (v !== null) obs.push([u, i, v]) }))
    const pred = () => R.map((_, u) => range(I).map(i => P[u].reduce((s, v, f) => s + v * Q[i][f], 0)))
    const rmse = () => Math.sqrt(mean(obs.map(([u, i, v]) => (v - P[u].reduce((s, x, f) => s + x * Q[i][f], 0)) ** 2)))
    const heat = (title: string) => {
      const Ph = pred()
      return { kind: 'heat' as const, title, rows: range(U).map(u => `user ${u}`), cols: range(I).map(i => `m${i}`), values: Ph, domain: [1, 5] as XY, texts: Ph.map((row, u) => row.map((v, i) => (R[u][i] === null ? `${fmt(v, 1)}?` : `${R[u][i]}`))), highlight: [] as XY[] }
    }
    rec.f(() => ({ line: 1, note: `${obs.length} known ratings, ${U * I - obs.length} blanks. Each user and movie gets ${k} hidden taste numbers.`, panels: [{ kind: 'heat', title: 'Observed ratings', rows: range(U).map(u => `user ${u}`), cols: range(I).map(i => `m${i}`), values: R, domain: [1, 5], fmt: 0 }] }))
    const E = +p.epochs, every = Math.max(1, Math.floor(E / 25))
    const curve: XY[] = []
    for (let ep = 0; ep < E; ep++) {
      for (const [u, i, v] of g.shuffle(obs)) {
        const e = v - P[u].reduce((s, x, f) => s + x * Q[i][f], 0)
        for (let f = 0; f < k; f++) { const pu = P[u][f]; P[u][f] += lr * (e * Q[i][f] - reg * pu); Q[i][f] += lr * (e * pu - reg * Q[i][f]) }
      }
      const err = rmse()
      curve.push([ep + 1, err])
      if (ep % every === 0 || ep === E - 1) {
        const c = curve.slice(), ee = ep
        rec.f(() => ({ line: 5, note: `Epoch ${ee + 1}: training RMSE ${fmt(err, 3)}. Cells with '?' are predictions for unseen pairs.`, vars: { epoch: ee + 1, rmse: fmt(err, 3) }, row: [ee + 1, fmt(err, 3)], panels: [heat('Reconstructed P·Qᵀ'), { kind: 'plane', title: 'Training RMSE', x: [0, E], y: [0, Math.max(...curve.map(q => q[1])) * 1.1], xLabel: 'epoch', yLabel: 'RMSE', paths: [{ pts: c, tone: 'accent', w: 2 }] }] }))
      }
    }
    rec.f(() => ({ line: 7, note: 'The blanks are now filled with predicted ratings you could recommend from.', panels: [heat('Final predictions')] }))
    return { headline: `Training RMSE ${fmt(rmse(), 3)} with ${k} latent factors`, metrics: { rmse: fmt(rmse(), 3) }, columns: ['epoch', 'RMSE'] }
  },
  complexity: { time: 'O(epochs · |observed| · r)', space: 'O((users + items) · r)', note: 'Cost grows with known ratings, not the full matrix.', model: n => n, sizes: [10, 20, 40, 80], gen: (n, s) => { const g = rng(s); return range(n).map(() => range(n).map(() => (g.next() < 0.3 ? null : 1 + g.int(5)))) } },
}
