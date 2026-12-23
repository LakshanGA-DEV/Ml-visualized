import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { detectTask, toCSV } from '../components/parse'
import PointPad from '../components/PointPad'
import { TOPIC_BY_CODE } from '../content/topics'
import { blobs, linearish, series, twoClassOverlap, values1d } from '../engine/datasets'
import { ALGO_BY_ID } from '../engine/registry'
import type { Pt } from '../engine/types'
import { useStore } from '../store'

const SUGGEST: Record<'labeled' | 'points' | 'values', { task: string; ids: string[] }[]> = {
  labeled: [
    { task: 'Classify the points', ids: ['logreg', 'knn', 'dtree', 'rforest', 'svm', 'gnb', 'softmax', 'adaboost'] },
    { task: 'Evaluate a classifier on it', ids: ['confusion', 'roc', 'kfold', 'lcurve', 'imbalance'] },
    { task: 'Use only a few labels', ids: ['labelprop', 'active'] },
  ],
  points: [
    { task: 'Predict y from x (regression)', ids: ['ols', 'biasvar', 'treereg', 'gbrt', 'forestreg', 'huber', 'uncert', 'regmetrics'] },
    { task: 'Find groups or structure (no labels)', ids: ['kmeans', 'dbscan', 'hierarchical', 'silhouette', 'pca', 'iforest'] },
  ],
  values: [
    { task: 'Find outliers', ids: ['iqr'] },
    { task: 'Forecast the next values', ids: ['forecast'] },
  ],
}

const SAMPLES = [
  { name: 'Hours studied vs marks', kind: 'points', make: () => toCSV.points(linearish(25, 3, 6, 30, 6).map(p => ({ x: Math.round(Math.abs(p.x) * 10) / 10, y: Math.min(100, Math.round(p.y)) })), false) },
  { name: 'Pass or fail (labelled)', kind: 'labeled', make: () => toCSV.points(twoClassOverlap(40, 5), true) },
  { name: 'Three groups (labelled)', kind: 'labeled', make: () => toCSV.points(blobs(36, 3, 2), true) },
  { name: 'Monthly attendance', kind: 'values', make: () => series(36, 4).join(', ') },
  { name: 'Scores with typos', kind: 'values', make: () => values1d(30, 2).join(', ') },
]

export default function Lab() {
  const [text, setText] = useState(SAMPLES[0].make())
  const [draw, setDraw] = useState<Pt[]>([])
  const [mode, setMode] = useState<'paste' | 'draw'>('paste')
  const setCustom = useStore(s => s.setCustom)
  const nav = useNavigate()
  useEffect(() => { document.title = 'Problem Lab | ML Visualized' }, [])
  const det = useMemo(() => (mode === 'paste' ? detectTask(text) : draw.length >= 4 ? { kind: draw.some(p => (p.label ?? 0) > 0) ? 'labeled' as const : 'points' as const, data: draw } : { error: 'Click at least 4 points.' }), [text, draw, mode])

  const open = (id: string) => {
    if ('error' in det) return
    const a = ALGO_BY_ID[id]
    let data = det.data
    if (a.data === 'points') data = (det.data as Pt[]).map(p => ({ x: p.x, y: p.y }))
    setCustom(id, data)
    nav(`/t/${a.topics[0]}?algo=${id}`)
  }

  return (
    <>
      <div className="page-title">
        <h1>Problem Lab</h1>
        <p>Bring your own numbers. The lab reads their shape, tells you which kinds of problem they fit, and opens the right visualiser with your data already loaded.</p>
      </div>
      <div className="tabs" role="tablist">
        <button role="tab" className="tab" aria-selected={mode === 'paste'} onClick={() => setMode('paste')}>Paste data</button>
        <button role="tab" className="tab" aria-selected={mode === 'draw'} onClick={() => setMode('draw')}>Draw points</button>
      </div>
      <div className="editor">
        <div>
          {mode === 'paste'
            ? <textarea aria-label="Your data" value={text} onChange={e => setText(e.target.value)} spellCheck={false} />
            : <PointPad pts={draw} labeled onChange={setDraw} />}
        </div>
        <div className="card side">
          {mode === 'paste' && (
            <>
              <p className="hint" style={{ margin: 0 }}>Formats the lab understands: one column of numbers; two columns x, y; or three columns x, y, class (0–4).</p>
              <div className="chips">{SAMPLES.map(s => <button key={s.name} className="chip" onClick={() => setText(s.make())}>{s.name}</button>)}</div>
            </>
          )}
          {mode === 'draw' && <p className="hint" style={{ margin: 0 }}>Use one class for clustering or regression-style data, two or more classes for classification.</p>}
          <div>
            <div className="hint">What the lab sees</div>
            <div style={{ fontSize: 17, fontWeight: 600 }} role="status">
              {'error' in det ? <span style={{ color: 'var(--bad)' }}>{det.error}</span>
                : det.kind === 'labeled' ? `${(det.data as Pt[]).length} labelled points, ${new Set((det.data as Pt[]).map(p => p.label)).size} classes`
                  : det.kind === 'points' ? `${(det.data as Pt[]).length} points (x, y), no labels`
                    : `${(det.data as number[]).length} numbers in one column`}
            </div>
          </div>
        </div>
      </div>
      {!('error' in det) && SUGGEST[det.kind].map(g => (
        <section key={g.task} style={{ marginTop: 26 }}>
          <h2 style={{ fontSize: 18 }}>{g.task}</h2>
          <div className="lab-results">
            {g.ids.map(id => {
              const a = ALGO_BY_ID[id]
              const t = TOPIC_BY_CODE[a.topics[0]]
              return (
                <button key={id} className="card algo-card" onClick={() => open(id)} style={{ textAlign: 'left', cursor: 'pointer', color: 'inherit' }}>
                  <span className="ac-code">{a.topics[0]}</span>
                  <h3>{a.name}</h3>
                  <p>{t.intuition.split('. ')[0].replace(/\.$/, '')}.</p>
                </button>
              )
            })}
          </div>
        </section>
      ))}
      <p className="hint" style={{ marginTop: 28 }}>Want to write a word problem instead? Turn it into numbers first (one row per example), then paste it here. Every topic page also has a <Link to="/t/M057?tab=data">Your problem</Link> tab for data shapes the lab does not cover, like tables, baskets, ratings and grid worlds.</p>
    </>
  )
}
