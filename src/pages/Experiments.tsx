import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { DATASETS, tableDataset, type Dataset } from '../content/datasets'
import { knobDefaults, MODEL_BY_ID, MODELS, type ExpResult, type Knob, type Task } from '../engine/experiments'
import { extent } from '../engine/math'
import { saveFile } from '../run'
import { dayKey, useStore, type SavedRun } from '../store'
import { Icon } from '../ui/icons'
import { PanelView } from '../viz/Panels'
import { benchEngine } from '../worker/client'
import { short } from './Datasets'

const START: Record<Task, string[]> = { classify: ['c-base', 'c-logreg', 'c-knn', 'c-tree', 'c-forest'], regress: ['r-base', 'r-linear', 'r-tree', 'r-forest', 'r-boost'] }
type Vals = Record<string, number | string>
const describe = (id: string, p: Vals) => MODEL_BY_ID[id].knobs.map(k => `${k.label} ${p[k.key]}`).join(', ') || '-'

export default function Experiments() {
  const [sp, setSp] = useSearchParams(), table = useStore(s => s.table), mine = useMemo(() => (table ? tableDataset(table) : null), [table]), id = sp.get('data') ?? 'iris'
  const [d, setD] = useState<Dataset | null>(null), [err, setErr] = useState('')
  useEffect(() => { document.title = 'Experiments | ML Visualizer' }, [])
  useEffect(() => {
    let on = true
    setErr('')
    if (id === 'mine') { setD(mine && 'data' in mine ? mine.data : null); if (!mine) setErr('You have no table yet. Add one on the Datasets page.'); else if ('error' in mine) setErr(mine.error); return }
    ;(DATASETS.find(x => x.id === id) ?? DATASETS[0]).load().then(x => { if (on) setD(x) }, () => { if (on) setErr('This dataset could not be loaded. Reload the page to try again.') })
    return () => { on = false }
  }, [id, mine])
  return (
    <>
      <div className="page-title"><h1>Experiments</h1><p>Compare models fairly: same rows, same folds, scaling learned inside each fold, and always a baseline to beat.</p></div>
      <div className="card pad16 ex-data">
        <label className="field inline">Dataset<select value={id} onChange={e => setSp({ data: e.target.value }, { replace: true })}><optgroup label="Real data">{DATASETS.filter(x => x.group === 'Real data').map(x => <option key={x.id} value={x.id}>{x.name}</option>)}</optgroup><optgroup label="Made for learning">{DATASETS.filter(x => x.group !== 'Real data').map(x => <option key={x.id} value={x.id}>{x.name}</option>)}</optgroup>{table && <optgroup label="Yours"><option value="mine">{table.name}</option></optgroup>}</select></label>
        {d && <span className="muted">{d.X.length} rows. Predict {d.target} ({d.task === 'classify' ? `${d.classes!.length} classes` : 'a number'}).</span>}<Link className="btn sm" to={`/datasets?id=${id}`}>Look at the data</Link>
        {err && <p className="status err" role="alert">{err}</p>}
      </div>
      {d && <Bench key={`${d.id}-${d.target}-${d.X.length}`} d={d} />}
      <History />
    </>
  )
}

function KnobField({ k, v, on, id }: { k: Knob; v: number | string; on: (v: number | string) => void; id: string }) {
  if (k.options) return <label className="knob" htmlFor={id}>{k.label}<select id={id} value={v} onChange={e => on(e.target.value)}>{k.options.map(o => <option key={o}>{o}</option>)}</select></label>
  const clean = (x: number) => Math.min(k.max!, Math.max(k.min!, Number.isFinite(x) ? x : Number(k.default)))
  return <label className="knob" htmlFor={id}>{k.label}<input id={id} type="number" min={k.min} max={k.max} step={k.step} value={v} onChange={e => on(e.target.value)} onBlur={e => on(k.step === 1 || k.step === 5 ? Math.round(clean(parseFloat(e.target.value))) : clean(parseFloat(e.target.value)))} /></label>
}

function Bench({ d }: { d: Dataset }) {
  const list = MODELS.filter(m => m.task === d.task), acc = d.task === 'classify'
  const [on, setOn] = useState<string[]>(START[d.task]), [vals, setVals] = useState<Record<string, Vals>>(() => Object.fromEntries(list.map(m => [m.id, knobDefaults(m)])))
  const [cols, setCols] = useState<number[]>(() => d.columns.map((_, i) => i)), [folds, setFolds] = useState(5), [seed, setSeed] = useState(1)
  const [res, setRes] = useState<ExpResult[]>([]), [state, setState] = useState<'idle' | 'run' | 'done'>('idle'), [err, setErr] = useState(''), [name, setName] = useState(''), [saved, setSaved] = useState(false), [ran, setRan] = useState<{ cols: number[]; folds: number; seed: number } | null>(null), addRun = useStore(s => s.addRun), live = useRef(0)
  useEffect(() => () => { live.current++ }, [])
  const minClass = acc ? Math.min(...d.classes!.map((_, c) => d.y.filter(v => v === c).length)) : Infinity, maxFolds = Math.max(2, Math.min(10, minClass))
  const k = Math.min(folds, maxFolds)
  const go = () => {
    const my = ++live.current, got: ExpResult[] = []
    setRes([]); setErr(''); setState('run'); setSaved(false); setRan({ cols, folds: k, seed })
    const params = (id: string) => Object.fromEntries(MODEL_BY_ID[id].knobs.map(q => [q.key, q.options ? vals[id][q.key] : Math.min(q.max!, Math.max(q.min!, Number(vals[id][q.key]) || Number(q.default)))]))
    benchEngine.experiment({ task: d.task, X: d.X.map(r => cols.map(c => r[c])), y: d.y, k: d.classes?.length ?? 0, folds: k, seed, models: list.filter(m => on.includes(m.id)).map(m => ({ id: m.id, params: params(m.id) })) }, r => { if (my === live.current) { got.push(r); setRes(got.slice()) } })
      .then(() => { if (my === live.current) setState('done') }, (e: Error) => { if (my === live.current) { setErr(e.message); setState(got.length ? 'done' : 'idle') } })
  }
  const flip = (id: string) => setOn(o => (o.includes(id) ? o.filter(x => x !== id) : [...o, id])), flipCol = (i: number) => setCols(c => (c.includes(i) ? c.filter(x => x !== i) : [...c, i].sort((a, b) => a - b)))
  const sorted = res.slice().sort((a, b) => b.mean - a.mean), best = sorted[0], base = res.find(r => r.id.endsWith('base')), fmt = (v: number) => (acc ? `${(100 * v).toFixed(1)}%` : v.toFixed(3))
  const tie = best && sorted.filter(r => r !== best && best.mean - r.mean <= Math.max(best.std, r.std) / Math.sqrt(best.scores.length) * 1.0)
  const save = () => { addRun({ id: `${Date.now()}`, at: dayKey(), name: name.trim() || `${d.name}, ${ran!.cols.length} feature${ran!.cols.length === 1 ? '' : 's'}`, task: d.task, dataset: d.name, features: ran!.cols.map(c => d.columns[c]).join(', '), folds: ran!.folds, seed: ran!.seed, rows: sorted.map(r => ({ model: MODEL_BY_ID[r.id].name, settings: describe(r.id, r.params), mean: r.mean, std: r.std })), note: '' }); setSaved(true) }
  return (
    <>
      <div className="ex-grid">
        <fieldset className="card pad16 ex-models"><legend>Models and settings</legend>
          {list.map(m => <div key={m.id} className={`ex-model${on.includes(m.id) ? ' on' : ''}`}><label><input type="checkbox" checked={on.includes(m.id)} onChange={() => flip(m.id)} /> {m.name}</label>{on.includes(m.id) && m.knobs.length > 0 && <div className="knobs">{m.knobs.map(q => <KnobField key={q.key} id={`${m.id}-${q.key}`} k={q} v={vals[m.id][q.key]} on={v => setVals(s => ({ ...s, [m.id]: { ...s[m.id], [q.key]: v } }))} />)}</div>}</div>)}
        </fieldset>
        <div className="card pad16 ex-setup">
          <fieldset><legend>Features ({cols.length} of {d.columns.length})</legend><div className="chips">{d.columns.map((c, i) => <button key={c} className="chip" aria-pressed={cols.includes(i)} onClick={() => flipCol(i)}>{c}</button>)}</div>{d.columns.length > 2 && <div className="row-gap wrap"><button className="btn ghost sm" onClick={() => setCols(d.columns.map((_, i) => i))}>All</button>{acc && <span className="muted">Pick exactly two to see decision regions.</span>}{!acc && <span className="muted">Pick exactly one to see the fitted curves.</span>}</div>}</fieldset>
          <div className="row-gap wrap"><label className="knob">Folds<input type="number" min={2} max={maxFolds} value={folds} onChange={e => setFolds(Math.max(2, Math.min(10, Math.round(+e.target.value) || 5)))} /></label><label className="knob">Seed<input type="number" min={1} max={999} value={seed} onChange={e => setSeed(Math.max(1, Math.min(999, Math.round(+e.target.value) || 1)))} /></label></div>
          {folds > maxFolds && <p className="muted">The smallest class has {minClass} rows, so {maxFolds} folds are used.</p>}
          <div className="row-gap wrap"><button className="btn primary big" disabled={state === 'run' || !on.length || !cols.length} onClick={go}><Icon name="flask" size={20} />{state === 'run' ? 'Running…' : 'Run experiment'}</button>{state === 'run' && <button className="btn" onClick={() => benchEngine.cancel()}>Stop</button>}</div>
          <p className="status" role="status">{state === 'run' ? `${res.length} of ${on.length} models finished` : !on.length ? 'Choose at least one model.' : !cols.length ? 'Choose at least one feature.' : ''}</p>{err && <p className="status err" role="alert">{err}</p>}
        </div>
      </div>
      {res.length > 0 && (
        <>
          <div className="stage ex-res">
            <div className="stage-head"><span className="live" aria-hidden="true" /><h2>{acc ? 'Accuracy' : 'R²'} over {ran!.folds} folds</h2></div>
            <div className="tbl-wrap" tabIndex={0}><table className="tbl"><thead><tr><th>Model</th><th>Settings</th><th>{acc ? 'Accuracy' : 'R²'}</th><th className="wide">Each fold</th><th>{acc ? 'Macro F1' : 'RMSE'}</th><th>On training rows</th></tr></thead>
              <tbody>{sorted.map((r, i) => <tr key={r.id} className={i === 0 ? 'hi' : ''}><td><b>{MODEL_BY_ID[r.id].name}</b></td><td>{describe(r.id, r.params)}</td><td><b>{fmt(r.mean)}</b> ± {fmt(r.std)}</td><td><FoldDots r={r} lo={Math.min(0.99, ...sorted.flatMap(q => q.scores))} /></td><td>{acc ? r.second.toFixed(3) : short(r.second)}</td><td>{fmt(r.train)}</td></tr>)}</tbody></table></div>
            {state === 'done' && best && <div className="verdict">
              <p><b>{MODEL_BY_ID[best.id].name}</b> scored highest with {fmt(best.mean)}.{base && best !== base ? ` The baseline gets ${fmt(base.mean)}, so the features ${best.mean - base.mean > 2 * best.std / Math.sqrt(best.scores.length) ? 'clearly help' : 'barely help'}.` : base ? ' Nothing beat the baseline, so these features do not predict the target.' : ''}</p>
              {tie && tie.length > 0 && <p>Too close to call: {tie.map(r => MODEL_BY_ID[r.id].name).join(', ')}. The gap is within the noise between folds, so prefer the simpler model.</p>}
              {res.filter(r => r.train - r.mean > (acc ? 0.08 : 0.2) && !r.id.endsWith('base')).length > 0 && <p>Overfitting to watch: {res.filter(r => r.train - r.mean > (acc ? 0.08 : 0.2)).map(r => `${MODEL_BY_ID[r.id].name} (${fmt(r.train)} on training rows, ${fmt(r.mean)} on new ones)`).join('; ')}.</p>}
            </div>}
          </div>
          {state === 'done' && <div className="card pad16 row-gap wrap"><input className="input" placeholder="Name this experiment" aria-label="Name this experiment" value={name} onChange={e => setName(e.target.value)} /><button className="btn primary" onClick={save} disabled={saved}>{saved ? 'Saved to the log' : 'Save to the log'}</button></div>}
          <Pictures d={d} res={sorted} cols={ran!.cols} />
        </>
      )}
    </>
  )
}
function FoldDots({ r, lo }: { r: ExpResult; lo: number }) {
  const a = Math.max(-0.2, lo - 0.02), x = (v: number) => 6 + (148 * (Math.max(a, v) - a)) / (1 - a)
  return <svg width="160" height="20" role="img" aria-label={`Fold scores ${r.scores.map(s => s.toFixed(3)).join(', ')}`}><line x1="6" x2="154" y1="10" y2="10" stroke="var(--axis)" />{r.scores.map((s, i) => <circle key={i} cx={x(s)} cy="10" r="4" fill="var(--c0)" opacity=".7" />)}<line x1={x(r.mean)} x2={x(r.mean)} y1="2" y2="18" stroke="var(--gold)" strokeWidth="2.500" /></svg>
}
function Pictures({ d, res, cols }: { d: Dataset; res: ExpResult[]; cols: number[] }) {
  const tones = ['c0', 'c1', 'c2', 'c3', 'c4'] as const
  if (d.task === 'classify') {
    const two = cols.length === 2 && d.classes!.length <= 5, P = two ? d.X.map((r, i) => ({ x: r[cols[0]], y: r[cols[1]], label: d.y[i] })) : [], e = two ? extent(P, 0.08) : null
    return <div className="stage"><div className="stage-head"><span className="live" aria-hidden="true" /><h2>{two ? 'Decision regions and confusion matrices' : 'Confusion matrices (rows: actual, columns: predicted)'}</h2></div><div className="panels grid-many">{res.map(r => <div key={r.id} className="pair"><h3>{MODEL_BY_ID[r.id].name}</h3>{two && r.region && e && <PanelView p={{ kind: 'plane', x: e.x, y: e.y, xLabel: d.columns[cols[0]], yLabel: d.columns[cols[1]], legend: d.classes!.map((c, i) => ({ tone: tones[i], label: c, c: i })), region: { ...r.region, o: 0.25 }, points: P.map(p => ({ x: p.x, y: p.y, c: p.label, r: 2.8 })) }} />}<PanelView p={{ kind: 'heat', rows: d.classes!, cols: d.classes!, values: r.confusion!, fmt: 0 }} /></div>)}</div></div>
  }
  return <div className="stage"><div className="stage-head"><span className="live" aria-hidden="true" /><h2>{cols.length === 1 ? 'Fitted curves' : 'Predicted against actual (each row predicted while held out)'}</h2></div><div className="panels grid-many">{res.map(r => { const one = cols.length === 1 && r.curve, P = d.y.map((y, i) => (one ? { x: d.X[i][cols[0]], y } : { x: y, y: r.pred[i] })), e = extent(one ? P : [...P, ...d.y.map(y => ({ x: y, y }))], 0.05); return <div key={r.id} className="pair"><h3>{MODEL_BY_ID[r.id].name}</h3><PanelView p={{ kind: 'plane', x: e.x, y: e.y, xLabel: one ? d.columns[cols[0]] : `actual ${d.target}`, yLabel: one ? d.target : 'predicted', paths: one ? [{ pts: r.curve!, tone: 'accent', w: 2.5 }] : [{ pts: [[e.x[0], e.x[0]], [e.x[1], e.x[1]]], tone: 'accent', dash: true, w: 2 }], points: P.map(p => ({ ...p, tone: 'c0' as const, r: 2.8, o: 0.75 })) }} /></div> })}</div></div>
}

function History() {
  const runs = useStore(s => s.runs), note = useStore(s => s.updateRun), del = useStore(s => s.removeRun), [open, setOpen] = useState('')
  const f = (r: SavedRun, v: number) => (r.task === 'classify' ? `${(100 * v).toFixed(1)}%` : v.toFixed(3))
  const csv = () => { const esc = (v: unknown) => `"${String(v).replace(/"/g, '""')}"`; saveFile('experiments.csv', [['date', 'name', 'dataset', 'features', 'folds', 'seed', 'model', 'settings', 'metric', 'mean', 'std', 'note'], ...runs.flatMap(r => r.rows.map(q => [r.at, r.name, r.dataset, r.features, r.folds, r.seed, q.model, q.settings, r.task === 'classify' ? 'accuracy' : 'R2', q.mean, q.std, r.note]))].map(r => r.map(esc).join(',')).join('\n'), 'text/csv') }
  return (
    <section className="card pad16 log"><div className="row-gap wrap"><h2>Experiment log</h2>{runs.length > 0 && <button className="btn sm" onClick={csv}><Icon name="download" size={16} />Export CSV</button>}</div>
      {!runs.length && <p className="muted">Saved experiments appear here with their data, features, folds, seed and settings, so you can repeat them.</p>}
      {runs.map(r => <div key={r.id} className="log-row"><button className="log-head" aria-expanded={open === r.id} onClick={() => setOpen(o => (o === r.id ? '' : r.id))}><b>{r.name}</b><span>{r.rows[0]?.model} {r.rows[0] && f(r, r.rows[0].mean)}</span><small>{r.at}</small></button>
        {open === r.id && <div className="log-body"><p className="muted">{r.dataset}. Features: {r.features}. {r.folds} folds, seed {r.seed}.</p><div className="tbl-wrap" tabIndex={0}><table className="tbl"><tbody>{r.rows.map(q => <tr key={q.model}><td>{q.model}</td><td>{q.settings}</td><td>{f(r, q.mean)} ± {f(r, q.std)}</td></tr>)}</tbody></table></div><label className="field">What did you learn?<textarea rows={2} value={r.note} onChange={e => note(r.id, e.target.value)} /></label><button className="btn sm" onClick={() => del(r.id)}>Delete</button></div>}</div>)}
    </section>
  )
}
