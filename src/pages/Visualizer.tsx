import { useEffect, useState, type CSSProperties } from 'react'
import { Link, Navigate, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import DataEditor from '../components/DataEditor'
import { ALGO_INFO, FAMILIES } from '../content/families'
import { TOPIC_BY_CODE } from '../content/topics'
import { ALGO_BY_ID, IN_ORDER } from '../engine/registry'
import type { Algo, ParamSpec, Params, Trace, XY } from '../engine/types'
import { StepTable } from '../player/Player'
import { decodeSettings, shareUrl, useRun, type Run } from '../run'
import { useStore } from '../store'
import { Icon } from '../ui/icons'
import Plane from '../viz/Plane'
import Stage, { CodeAndVars, useStage } from '../viz/Stage'
import { benchEngine } from '../worker/client'

export default function Visualizer() {
  const { id } = useParams(), last = useStore(s => s.lastAlgo)
  const algo = id ? ALGO_BY_ID[id] : undefined
  if (!id) return <Navigate to={`/visualizer/${ALGO_BY_ID[last] ? last : 'kmeans'}`} replace />
  if (!algo) return <div className="page-title"><h1>No visualizer called {id}</h1><p><Link className="btn" to="/algorithms">See all algorithms</Link></p></div>
  return <Workspace key={algo.id} algo={algo} />
}

type Tab = 'watch' | 'data' | 'cost'
const TABS: { id: Tab; label: string }[] = [{ id: 'watch', label: 'Visualize' }, { id: 'data', label: 'Your data' }, { id: 'cost', label: 'Complexity' }]

function Workspace({ algo }: { algo: Algo }) {
  const [sp, setSp] = useSearchParams(), nav = useNavigate(), run = useRun(algo), st = useStage(algo, run, true)
  const tab = (TABS.some(t => t.id === sp.get('tab')) ? sp.get('tab') : 'watch') as Tab
  const set = (v: string) => { const n = new URLSearchParams(sp); if (v === 'watch') n.delete('tab'); else n.set('tab', v); setSp(n, { replace: true }) }
  const side = useStore(s => s.side), setSide = useStore(s => s.setSide)
  const setParams = useStore(s => s.setParams), setPreset = useStore(s => s.setPreset), openAlgo = useStore(s => s.openAlgo)
  useEffect(() => { openAlgo(algo.id); document.title = `${algo.name} | ML Visualizer` }, [algo, openAlgo])
  // A shared link carries settings in ?p=…; apply them once, then tidy the URL.
  useEffect(() => {
    const raw = sp.get('p')
    if (!raw) return
    const d = decodeSettings(raw)
    if (d) {
      const { $preset, $seed, ...params } = d
      if (algo.presets.some(p => p.id === $preset)) setPreset(algo.id, String($preset))
      if (Number.isInteger($seed)) run.setSeed(Number($seed))
      setParams(algo.id, params) // cleaned against the data before every run
    }
    const n = new URLSearchParams(sp); n.delete('p'); setSp(n, { replace: true })
  }, [algo.id, sp.get('p')]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="workspace">
      <h1 className="sr-only">{algo.name}, step by step</h1>
      <div className="ws-head">
        <label className="ws-pick"><span className="sr-only">Algorithm</span>
          <select value={algo.id} onChange={e => nav(`/visualizer/${e.target.value}`)}>
            {FAMILIES.map(f => <optgroup key={f.name} label={f.name}>{IN_ORDER.filter(a => ALGO_INFO[a.id].family === f.name).map(a => <option key={a.id} value={a.id}>{a.name}</option>)}</optgroup>)}
          </select>
        </label>
        <div className="tabs" role="tablist" aria-label="Views" onKeyDown={e => {
          if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return
          const n = TABS[(TABS.findIndex(t => t.id === tab) + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length]
          set(n.id); requestAnimationFrame(() => document.getElementById(`tab-${n.id}`)?.focus())
        }}>
          {TABS.map(t => <button key={t.id} id={`tab-${t.id}`} role="tab" className="tab" aria-selected={tab === t.id} aria-controls="ws-panel" tabIndex={tab === t.id ? 0 : -1} onClick={() => set(t.id)}>{t.label}</button>)}
        </div>
        <div className="ws-links">{algo.topics.slice(0, 3).map(c => <Link key={c} className="btn sm" to={`/learn/${c}`} title={TOPIC_BY_CODE[c].title}><Icon name="book" size={16} />Lesson {c}</Link>)}</div>
      </div>
      <div id="ws-panel" role="tabpanel" aria-labelledby={`tab-${tab}`}>
        {tab === 'watch' && (
          <>
            <div className="ws-grid">
              <Stage run={run} st={st} />
              <div className="ws-side">
                {hasSettings(algo) && <div className="tabs" role="group" aria-label="Beside the screen">
                  <button className="tab" aria-pressed={side === 'code'} onClick={() => setSide('code')}>Code</button>
                  <button className="tab" aria-pressed={side === 'settings'} onClick={() => setSide('settings')}>Settings and data</button>
                </div>}
                {side === 'settings' && hasSettings(algo) ? <Settings run={run} /> : <CodeAndVars run={run} st={st} />}
              </div>
            </div>
            {run.trace && (
              <>
                <div className="card result"><span className="headline">{run.trace.headline}</span>{run.trace.metrics && Object.entries(run.trace.metrics).map(([k, v]) => <span key={k} className="metric">{k} <b>{String(v)}</b></span>)}</div>
                <StepTable trace={run.trace} i={st.pl.i} onJump={st.pl.jump} />
              </>
            )}
          </>
        )}
        {tab === 'data' && <DataEditor algo={algo} current={run.data} onUse={d => { run.applyCustom(d); set('watch') }} />}
        {tab === 'cost' && <Complexity algo={algo} params={run.params} trace={run.trace} />}
      </div>
    </div>
  )
}

const hasSettings = (a: Algo) => a.data !== 'none' || a.params.length > 0
export function Settings({ run }: { run: Run }) {
  const { algo } = run, [copied, setCopied] = useState('')
  const copy = async () => { try { await navigator.clipboard.writeText(shareUrl(run)); setCopied('Copied') } catch { setCopied('Copy failed') } setTimeout(() => setCopied(''), 2000) }
  const samples = algo.data !== 'none' && !run.usingCustom && algo.data !== 'grid' && algo.data !== 'transactions'
  return (
    <div className="card settings">
      <div className="card-title"><b>Settings</b><span className="row-gap">{algo.params.length > 0 && <button className="btn ghost sm" onClick={run.resetParams}>Reset</button>}<button className="btn ghost sm" onClick={copy}><Icon name="link" size={15} />{copied || 'Share'}</button></span></div>
      <div className="fields">
        {algo.data !== 'none' && (
          <div className="field">
            <label htmlFor="preset">Data</label>
            <select id="preset" value={run.presetId} onChange={e => run.choosePreset(e.target.value)}>
              {algo.presets.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
              {run.hasCustom && <option value="custom">Your data</option>}
            </select>
          </div>
        )}
        {(samples || run.usingCustom) && <div className="field btns">{samples && <button className="btn sm" onClick={run.newSample}><Icon name="refresh" size={15} />New sample</button>}{run.usingCustom && <button className="btn sm" onClick={run.clearCustom}>Forget my data</button>}</div>}
        {run.specs.map(s => <Field key={s.key} s={s} value={run.params[s.key]} onChange={v => run.setParam(s.key, v)} />)}
      </div>
    </div>
  )
}

function Field({ s, value, onChange }: { s: ParamSpec; value: number | string; onChange: (v: number | string) => void }) {
  const id = `p-${s.key}`
  if (s.type === 'range') return <div className="field" title={s.hint}><label htmlFor={id}>{s.label} <output>{value}</output></label><input id={id} type="range" min={s.min} max={s.max} step={s.step} value={value} style={{ '--v': `${(100 * (Number(value) - s.min)) / (s.max - s.min)}%` } as CSSProperties} onChange={e => onChange(+e.target.value)} /></div>
  if (s.type === 'select') return <div className="field" title={s.hint}><label htmlFor={id}>{s.label}</label><select id={id} value={value} onChange={e => onChange(e.target.value)}>{s.options.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}</select></div>
  return <TextField id={id} s={s} value={String(value)} onChange={onChange} />
}
function TextField({ id, s, value, onChange }: { id: string; s: ParamSpec; value: string; onChange: (v: string) => void }) {
  const [v, setV] = useState(value)
  useEffect(() => setV(value), [value])
  return <div className="field wide"><label htmlFor={id}>{s.label}</label><input id={id} type="text" value={v} onChange={e => setV(e.target.value)} onBlur={() => onChange(v)} onKeyDown={e => { if (e.key === 'Enter') onChange(v) }} /></div>
}

function Complexity({ algo, params, trace }: { algo: Algo; params: Params; trace: Trace | null }) {
  const cx = algo.complexity, [pts, setPts] = useState<XY[]>([]), [state, setState] = useState<'idle' | 'running' | 'done' | 'error'>('idle'), [msg, setMsg] = useState('')
  const measure = () => {
    setPts([]); setState('running')
    const acc: XY[] = []
    benchEngine.bench(algo.id, params, (n, ms) => { acc.push([n, ms]); setPts(acc.slice()) }).then(() => setState('done')).catch((e: Error) => { setState('error'); setMsg(e.message) })
  }
  const last = pts[pts.length - 1], k = last ? last[1] / Math.max(1e-9, cx.model(last[0])) : 0, end = cx.sizes[cx.sizes.length - 1]
  const model: XY[] = pts.length ? Array.from({ length: 40 }, (_, i) => { const n = cx.sizes[0] + (i / 39) * (end - cx.sizes[0]); return [n, k * cx.model(n)] as XY }) : []
  const yMax = Math.max(1, ...pts.map(p => p[1]), ...model.map(p => p[1])) * 1.1
  return (
    <div className="cx-grid">
      {cx.sizes.length > 0 ? (
        <div className="panel">
          <div className="panel-title">Run time on this device against the theory</div>
          <Plane p={{ kind: 'plane', x: [0, end * 1.05], y: [0, yMax], xLabel: 'input size n', yLabel: 'milliseconds', legend: [{ tone: 'accent', label: 'measured (median of 3)' }, { tone: 'muted', label: `theory ${cx.time}, scaled to fit` }], paths: [{ pts: model, tone: 'muted', dash: true, w: 2 }, { pts, tone: 'accent', w: 2.5 }], points: pts.map(([x, y]) => ({ x, y, c: -1, tone: 'accent' as const, r: 5 })) }} />
          <div className="row-gap wrap"><button className="btn primary" onClick={measure} disabled={state === 'running'}>{state === 'running' ? 'Measuring…' : pts.length ? 'Measure again' : 'Measure on this device'}</button><span className={`status${state === 'error' ? ' err' : ''}`} role="status">{state === 'error' ? msg : state === 'done' ? 'Points near the dashed curve confirm the growth rate.' : `Sizes: ${cx.sizes.join(', ')}`}</span></div>
          {pts.length > 0 && <table className="tbl"><thead><tr><th>n</th><th>measured ms</th><th>theory (scaled) ms</th></tr></thead><tbody>{pts.map(([n, ms]) => <tr key={n}><td>{n}</td><td>{ms.toFixed(2)}</td><td>{(k * cx.model(n)).toFixed(2)}</td></tr>)}</tbody></table>}
        </div>
      ) : <div className="card pad16"><p>This visualizer runs on a fixed teaching example, so timing it would not say much. The growth rates still describe the real algorithm.</p></div>}
      <div className="card cx-facts">
        <div><div className="k">Time</div><div className="bigo">{cx.time}</div></div><div><div className="k">Space</div><div className="bigo">{cx.space}</div></div>
        {cx.note && <div><div className="k">Why</div><div>{cx.note}</div></div>}
        {trace && <div><div className="k">Your last run</div><div>{trace.frames.length} recorded steps, computed in {trace.ms.toFixed(1)} ms</div></div>}
      </div>
    </div>
  )
}
