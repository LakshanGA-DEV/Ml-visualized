import { useEffect, useMemo, useState, type ChangeEvent } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { detectTask } from '../components/parse'
import PointPad from '../components/PointPad'
import { DATASETS, readTable, tableDataset, toPoints, type Dataset } from '../content/datasets'
import { extent, mean, median, sampleStd } from '../engine/math'
import { ALGO_BY_ID } from '../engine/registry'
import type { AnyData, Pt } from '../engine/types'
import { useStore } from '../store'
import { Icon } from '../ui/icons'
import Plane from '../viz/Plane'

type Shape = 'labeled' | 'points' | 'values'
const SUGGEST: Record<Shape, { task: string; ids: string[] }[]> = {
  labeled: [{ task: 'Classify', ids: ['logreg', 'knn', 'dtree', 'rforest', 'svm', 'gnb', 'mlp', 'gbclf', 'softmax', 'ovr'] }, { task: 'Evaluate', ids: ['confusion', 'roc', 'kfold', 'lcurve', 'imbalance'] }],
  points: [{ task: 'Predict y from x', ids: ['ols', 'biasvar', 'treereg', 'gbrt', 'xgb', 'forestreg', 'huber', 'conformal', 'assumptions'] }, { task: 'Find structure', ids: ['kmeans', 'elbow', 'dbscan', 'hierarchical', 'pca', 'iforest'] }],
  values: [{ task: 'Study one column', ids: ['iqr', 'forecast'] }],
}
export const short = (v: number) => (Math.abs(v) >= 1000 ? v.toFixed(0) : String(+v.toPrecision(4)))

/** Send data to a visualizer and open it. */
function useOpen() {
  const set = useStore(s => s.setCustom), nav = useNavigate()
  return (id: string, d: AnyData) => { const pts = ALGO_BY_ID[id].data === 'points' && Array.isArray(d) ? (d as Pt[]).map(p => ({ x: p.x, y: p.y })) : d; set(id, pts); nav(`/visualizer/${id}`) }
}
function Suggest({ shape, data }: { shape: Shape; data: () => AnyData }) {
  const open = useOpen()
  return <>{SUGGEST[shape].map(g => <div key={g.task} className="sug"><b>{g.task}</b><div className="chips">{g.ids.map(id => <button key={id} className="chip" onClick={() => open(id, data())}>{ALGO_BY_ID[id].name}</button>)}</div></div>)}</>
}

export default function Datasets() {
  const [sp, setSp] = useSearchParams(), id = sp.get('id') ?? 'iris', table = useStore(s => s.table), [data, setData] = useState<Dataset | null>(null), [err, setErr] = useState('')
  const mine = useMemo(() => (table ? tableDataset(table) : null), [table])
  useEffect(() => { document.title = 'Datasets | ML Visualizer' }, [])
  useEffect(() => {
    let on = true
    setErr('')
    if (id === 'mine' || id === 'add') { setData(mine && 'data' in mine ? mine.data : null); return }
    ;(DATASETS.find(d => d.id === id) ?? DATASETS[0]).load().then(d => { if (on) setData(d) }, () => { if (on) setErr('This dataset could not be loaded. Reload the page to try again.') })
    return () => { on = false }
  }, [id, mine])
  const pick = (v: string) => setSp({ id: v }, { replace: true })
  return (
    <>
      <div className="page-title"><h1>Datasets</h1><p>Look at the data first. Then send two columns to a visualizer, or compare models on the whole table.</p></div>
      <div className="ds">
        <div className="card ds-list">
          {(['Real data', 'Made for learning'] as const).map(g => <div key={g}><h2>{g}</h2>{DATASETS.filter(d => d.group === g).map(d => <button key={d.id} aria-pressed={d.id === id} onClick={() => pick(d.id)}><b>{d.name}</b><small>{d.size}, {d.task === 'classify' ? 'classification' : 'regression'}</small></button>)}</div>)}
          <div><h2>Yours</h2>{table && <button aria-pressed={id === 'mine'} onClick={() => pick('mine')}><b>{table.name}</b><small>{table.rows.length} rows, {table.columns.length} columns</small></button>}<button aria-pressed={id === 'add'} onClick={() => pick('add')}><b>+ Add your own</b><small>Upload, paste or draw</small></button></div>
        </div>
        <div className="ds-main">
          {err && <p className="status err" role="alert">{err}</p>}
          {id === 'add' ? <Add onTable={() => pick('mine')} /> : id === 'mine' && table && <Mine notes={mine && 'data' in mine ? mine.notes : []} error={mine && 'error' in mine ? mine.error : ''} />}
          {id === 'mine' && !table && <Add onTable={() => pick('mine')} />}
          {id !== 'add' && data && <Detail key={`${data.id}${data.target}${data.columns.length}`} d={data} />}
        </div>
      </div>
    </>
  )
}

function Detail({ d }: { d: Dataset }) {
  const classify = d.task === 'classify', best = d.id === 'iris' ? [2, 3] : d.id === 'cancer' ? [0, 7] : d.id === 'wine' ? [6, 9] : d.id === 'diabetes' ? [2, 0] : [0, Math.min(1, d.columns.length - 1)]
  const [a, setA] = useState(best[0]), [b, setB] = useState(best[1])
  const pts = useMemo(() => toPoints(d, a, b), [d, a, b]), e = extent(pts, 0.06), few = !d.classes || d.classes.length <= 5
  const sel = (v: number, on: (n: number) => void, label: string) => <label className="field inline">{label}<select value={v} onChange={ev => on(+ev.target.value)}>{d.columns.map((c, i) => <option key={c} value={i}>{c}</option>)}</select></label>
  const sum = [...d.columns.map((c, j) => ({ c, v: d.X.map(r => r[j]) })), ...(classify ? [] : [{ c: `${d.target} (target)`, v: d.y }])]
  return (
    <>
      <div className="card pad16 ds-head"><div><h2>{d.name}</h2><p>{d.about}</p><small className="muted">{d.X.length} rows, {d.columns.length} feature{d.columns.length === 1 ? '' : 's'}. Predict {classify ? `${d.target}: ${d.classes!.map((c, i) => `${c} (${d.y.filter(v => v === i).length})`).join(', ')}` : d.target}. Source: {d.source}.</small></div><Link className="btn primary" to={`/experiments?data=${d.id}`}><Icon name="flask" size={18} />Compare models</Link></div>
      <div className="stage">
        <div className="stage-head"><span className="live" aria-hidden="true" /><h2>{classify ? `${d.columns[b]} against ${d.columns[a]}` : `${d.target} against ${d.columns[a]}`}</h2>{d.columns.length > 1 && <div className="row-gap wrap">{sel(a, setA, 'Across')}{classify && sel(b, setB, 'Up')}</div>}</div>
        <div className="panels n1"><figure className="panel"><Plane p={{ kind: 'plane', x: e.x, y: e.y, xLabel: d.columns[a], yLabel: classify ? d.columns[b] : d.target, legend: classify && few ? d.classes!.map((c, i) => ({ tone: (['c0', 'c1', 'c2', 'c3', 'c4'] as const)[i], label: c, c: i })) : undefined, points: pts.map(p => ({ x: p.x, y: p.y, c: classify && few ? p.label : undefined, tone: classify && few ? undefined : 'c0', r: 3.8 })) }} /></figure></div>
        {pts.length < d.X.length && <p className="muted">Showing an even sample of {pts.length} of the {d.X.length} rows.</p>}
      </div>
      <div className="card pad16"><h2>Open these two columns in a visualizer</h2>{few ? <Suggest shape={classify ? 'labeled' : 'points'} data={() => pts} /> : <p className="muted">The visualizers show up to five classes. Compare models handles this table.</p>}</div>
      <div className="card"><div className="card-title"><b>Summary</b><span>like df.describe()</span></div><div className="tbl-wrap" tabIndex={0}><table className="tbl"><thead><tr><th>column</th><th>mean</th><th>std</th><th>min</th><th>median</th><th>max</th></tr></thead><tbody>{sum.map(({ c, v }) => <tr key={c}><td>{c}</td><td>{short(mean(v))}</td><td>{short(sampleStd(v))}</td><td>{short(Math.min(...v))}</td><td>{short(median(v))}</td><td>{short(Math.max(...v))}</td></tr>)}</tbody></table></div></div>
      <div className="card"><div className="card-title"><b>First rows</b><span>like df.head()</span></div><div className="tbl-wrap" tabIndex={0}><table className="tbl"><thead><tr>{d.columns.map(c => <th key={c}>{c}</th>)}<th>{d.target}</th></tr></thead><tbody>{d.X.slice(0, 8).map((r, i) => <tr key={i}>{r.map((v, j) => <td key={j}>{short(v)}</td>)}<td>{classify ? d.classes![d.y[i]] : short(d.y[i])}</td></tr>)}</tbody></table></div></div>
    </>
  )
}

function Mine({ notes, error }: { notes: string[]; error: string }) {
  const table = useStore(s => s.table)!, set = useStore(s => s.setTable)
  return (
    <div className="card pad16 mine">
      <label className="field inline">Column to predict<select value={table.target} onChange={e => set({ ...table, target: e.target.value })}>{table.columns.map(c => <option key={c}>{c}</option>)}</select></label>
      <button className="btn sm" onClick={() => set(null)}>Remove this table</button>
      {notes.map(n => <p key={n} className="muted">{n}</p>)}{error && <p className="status err" role="alert">{error}</p>}
    </div>
  )
}

const SAMPLE = 'hours,attendance,sleep,passed\n2,60,6,no\n5,85,7,yes\n1,55,5,no\n6,90,7,yes\n4,70,6,yes\n3,65,8,no\n7,95,6,yes\n2.5,72,7,no\n5.5,78,5,yes\n3.5,88,8,yes\n1.5,80,6,no\n4.5,62,7,yes'
function Add({ onTable }: { onTable: () => void }) {
  const [mode, setMode] = useState<'table' | 'points' | 'draw'>('table'), [text, setText] = useState(SAMPLE), [name, setName] = useState('My table'), [quick, setQuick] = useState('12, 15, 14, 10, 18, 95, 13, 16, 11, 14, 15, 9'), [err, setErr] = useState(''), [draw, setDraw] = useState<Pt[]>([]), set = useStore(s => s.setTable)
  const upload = async (e: ChangeEvent<HTMLInputElement>) => { const input = e.target, f = input.files?.[0]; if (!f) return; if (f.size > 3e6) setErr('Use a file under 3 MB.'); else { setText(await f.text()); setName(f.name.replace(/\.\w+$/, '')); setErr('') } input.value = '' }
  const use = () => { const r = readTable(text, name.trim() || 'My table'); if (!r.ok) { setErr(r.error); return } setErr(''); set(r.table); onTable() }
  const det = useMemo(() => (mode === 'points' ? detectTask(quick) : draw.length >= 4 ? { kind: draw.some(p => (p.label ?? 0) > 0) ? 'labeled' as const : 'points' as const, data: draw } : { error: 'Click at least 4 points.' }), [mode, quick, draw])
  return (
    <div className="card pad16 add">
      <h2>Add your own data</h2><p className="muted">Nothing is uploaded. Your data stays in this browser.</p>
      <div className="chips" role="group" aria-label="How">{([['table', 'CSV table'], ['points', 'A few numbers'], ['draw', 'Draw points']] as const).map(([v, l]) => <button key={v} className="chip" aria-pressed={mode === v} onClick={() => { setMode(v); setErr('') }}>{l}</button>)}</div>
      {mode === 'table' && <><p>First line: column names. Any column can be the target. Text is fine there; features need numbers.</p><textarea rows={11} aria-label="CSV table" value={text} spellCheck={false} onChange={e => setText(e.target.value)} />
        <div className="row-gap wrap"><label className="btn"><Icon name="data" size={17} />Choose a CSV file<input className="sr-only" type="file" accept=".csv,.tsv,.txt,text/csv" onChange={upload} /></label><input className="input" aria-label="Table name" value={name} onChange={e => setName(e.target.value)} /><button className="btn primary" onClick={use}>Use this table</button></div></>}
      {mode === 'points' && <><p>One column of numbers, two columns x, y, or three columns x, y, class (0–4).</p><textarea rows={8} aria-label="Numbers" value={quick} spellCheck={false} onChange={e => setQuick(e.target.value)} /></>}
      {mode === 'draw' && <PointPad pts={draw} labeled onChange={setDraw} />}
      {mode !== 'table' && ('error' in det ? <p className="status err" role="status">{det.error}</p> : <><p role="status">{det.kind === 'values' ? `${det.data.length} numbers in one column` : `${det.data.length} points${det.kind === 'labeled' ? ' with classes' : ''}`}. Open them in:</p><Suggest shape={det.kind} data={() => det.data as AnyData} /></>)}
      {err && <p className="status err" role="alert">{err}</p>}
    </div>
  )
}
