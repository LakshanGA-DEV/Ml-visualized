import katex from 'katex'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import DataEditor from '../components/DataEditor'
import { MODULES, TOPICS, TOPIC_BY_CODE, type Topic } from '../content/topics'
import { algosForTopic, defaultParams } from '../engine/registry'
import type { Algo, AnyData, ParamSpec, Params, Trace, XY } from '../engine/types'
import { CodePanel, PlayerBar, StepTable, VarsPanel, stickyPanels, usePlayer, usePlayerKeys } from '../player/Player'
import { CHECKS, useStore } from '../store'
import { PanelView } from '../viz/Panels'
import Plane from '../viz/Plane'
import { engine } from '../worker/client'

type Tab = 'visualize' | 'summary' | 'complexity' | 'data'
const TABS: { id: Tab; label: string }[] = [
  { id: 'visualize', label: 'Visualize' },
  { id: 'summary', label: 'Summary' },
  { id: 'complexity', label: 'Complexity' },
  { id: 'data', label: 'Your problem' },
]

export default function TopicPage() {
  const { code = '' } = useParams()
  const topic = TOPIC_BY_CODE[code.toUpperCase()]
  if (!topic) return <div className="page-title"><h1>No topic called {code}</h1><p><Link className="btn" to="/">Back to the board</Link></p></div>
  return <TopicInner key={topic.code} topic={topic} />
}

function TopicInner({ topic }: { topic: Topic }) {
  const [sp, setSp] = useSearchParams()
  const algos = algosForTopic(topic.code)
  const algo = algos.find(a => a.id === sp.get('algo')) ?? algos[0]
  const tab = (TABS.some(t => t.id === sp.get('tab')) ? sp.get('tab') : 'visualize') as Tab
  const set = (k: string, v: string) => { const n = new URLSearchParams(sp); n.set(k, v); setSp(n, { replace: true }) }
  const visit = useStore(s => s.visit)
  useEffect(() => { visit(topic.code); document.title = `${topic.code} ${topic.title} | ML Visualized` }, [topic, visit])
  const idx = TOPICS.findIndex(t => t.code === topic.code)
  const prev = TOPICS[idx - 1], next = TOPICS[idx + 1]
  const mod = MODULES.find(m => m.id === topic.module)

  // shared run state so the "Your problem" tab can feed the visualiser
  const run = useRun(algo)

  return (
    <>
      <div className="topic-head">
        <div className="topic-title">
          <Link className="crumb" to="/">Board</Link>
          <div className="t-code" style={{ marginTop: 8 }}>{topic.code}</div>
          <h1>{topic.title}</h1>
          <div className="t-module">{mod?.name}</div>
        </div>
        <div className="topic-nav">
          {prev && <Link className="btn ghost" to={`/t/${prev.code}`} aria-label={`Previous topic ${prev.title}`}>{prev.code}</Link>}
          {next && <Link className="btn ghost" to={`/t/${next.code}`} aria-label={`Next topic ${next.title}`}>{next.code}</Link>}
        </div>
      </div>
      <div className="tabs" role="tablist">
        {TABS.map(t => <button key={t.id} role="tab" className="tab" aria-selected={tab === t.id} onClick={() => set('tab', t.id)}>{t.label}</button>)}
        {algos.length > 1 && (
          <label style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, color: 'var(--chalk-2)', paddingRight: 4 }}>
            Visualiser
            <select value={algo.id} onChange={e => set('algo', e.target.value)} style={{ background: 'var(--night)', border: '1px solid var(--line)', borderRadius: 4, padding: '5px 6px' }}>
              {algos.map(a => <option key={a.id} value={a.id}>{a.name}</option>)}
            </select>
          </label>
        )}
      </div>
      {tab === 'visualize' && <Visualize algo={algo} run={run} />}
      {tab === 'summary' && <Summary topic={topic} />}
      {tab === 'complexity' && <Complexity algo={algo} params={run.params} trace={run.trace} />}
      {tab === 'data' && <DataEditor key={algo.id} algo={algo} current={run.data} onUse={d => { run.useCustom(d); set('tab', 'visualize') }} />}
    </>
  )
}

// ---------------------------------------------------------------- running
function useRun(algo: Algo) {
  const saved = useStore(s => s.params[algo.id])
  const presetId = useStore(s => s.preset[algo.id])
  const custom = useStore(s => s.custom[algo.id])
  const setParamsStore = useStore(s => s.setParams)
  const setPreset = useStore(s => s.setPreset)
  const setCustom = useStore(s => s.setCustom)
  const [seed, setSeed] = useState(7)
  const params: Params = useMemo(() => ({ ...defaultParams(algo), ...(saved ?? {}) }), [algo, saved])
  const preset = algo.presets.find(p => p.id === presetId) ?? algo.presets[0]
  const usingCustom = presetId === 'custom' && custom !== undefined
  const data: AnyData = useMemo(() => (usingCustom ? custom : preset?.make(seed) ?? null), [usingCustom, custom, preset, seed])
  const [trace, setTrace] = useState<Trace | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const latest = useRef(0)

  useEffect(() => {
    const id = ++latest.current
    setBusy(true)
    const t = window.setTimeout(() => {
      engine.run(algo.id, data, params, seed)
        .then(tr => { if (id === latest.current) { setTrace(tr); setError(null) } })
        .catch((e: Error) => { if (id === latest.current) setError(e.message) })
        .finally(() => { if (id === latest.current) setBusy(false) })
    }, 180)
    return () => window.clearTimeout(t)
  }, [algo.id, data, params, seed])

  return {
    algo, params, data, trace, busy, error, seed, usingCustom, presetId: usingCustom ? 'custom' : preset?.id,
    setParam: (k: string, v: number | string) => setParamsStore(algo.id, { ...params, [k]: v }),
    resetParams: () => setParamsStore(algo.id, defaultParams(algo)),
    choosePreset: (id: string) => setPreset(algo.id, id),
    newSample: () => setSeed(s => s + 1),
    useCustom: (d: AnyData) => setCustom(algo.id, d),
  }
}
type Run = ReturnType<typeof useRun>

function Field({ s, value, onChange }: { s: ParamSpec; value: number | string; onChange: (v: number | string) => void }) {
  const id = `p-${s.key}`
  if (s.type === 'range') return (
    <div className="field" title={s.hint}>
      <label htmlFor={id}>{s.label} <output>{value}</output></label>
      <input id={id} type="range" min={s.min} max={s.max} step={s.step} value={value} onChange={e => onChange(+e.target.value)} />
    </div>
  )
  if (s.type === 'select') return (
    <div className="field" title={s.hint}>
      <label htmlFor={id}>{s.label}</label>
      <select id={id} value={value} onChange={e => onChange(e.target.value)}>{s.options.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}</select>
    </div>
  )
  return <TextField id={id} s={s} value={String(value)} onChange={onChange} />
}
function TextField({ id, s, value, onChange }: { id: string; s: ParamSpec; value: string; onChange: (v: string) => void }) {
  const [v, setV] = useState(value)
  useEffect(() => setV(value), [value])
  return (
    <div className="field wide">
      <label htmlFor={id}>{s.label}</label>
      <input id={id} type="text" value={v} onChange={e => setV(e.target.value)} onBlur={() => onChange(v)} onKeyDown={e => { if (e.key === 'Enter') onChange(v) }} />
    </div>
  )
}

// ---------------------------------------------------------------- visualize
function Visualize({ algo, run }: { algo: Algo; run: Run }) {
  const trace = run.trace && run.trace.algoId === algo.id ? run.trace : null
  const frames = trace?.frames ?? []
  const panelsAt = useMemo(() => stickyPanels(frames), [frames])
  const pl = usePlayer(frames.length, trace)
  usePlayerKeys(pl, frames.length)
  const f = frames[pl.i], prevF = frames[pl.i - 1]

  return (
    <>
      <div className="controls">
        {algo.data !== 'none' && (
          <div className="field">
            <label htmlFor="preset">Data</label>
            <select id="preset" value={run.presetId} onChange={e => run.choosePreset(e.target.value)}>
              {algo.presets.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
              {run.usingCustom && <option value="custom">Your data</option>}
            </select>
          </div>
        )}
        {algo.data !== 'none' && !run.usingCustom && algo.data !== 'grid' && algo.data !== 'transactions' && <button className="btn" onClick={run.newSample}>New sample</button>}
        {algo.params.map(s => <Field key={s.key} s={s} value={run.params[s.key]} onChange={v => run.setParam(s.key, v)} />)}
        {algo.params.length > 0 && <button className="btn ghost" onClick={run.resetParams}>Reset settings</button>}
        <span className={`status${run.error ? ' err' : ''}`} role="status">
          {run.error ? run.error : run.busy ? 'Running…' : trace ? `${trace.frames.length} steps computed in ${trace.ms.toFixed(1)} ms${trace.truncated ? ' (long run: middle steps condensed)' : ''}` : ''}
        </span>
      </div>
      {run.busy && <div className="loading-bar" aria-hidden="true" style={{ marginBottom: 10 }} />}

      {trace && f ? (
        <>
          <div className="vis-grid">
            <div style={{ display: 'grid', gap: 12 }}>
              <CodePanel code={trace.code} line={f.line} prevLine={prevF?.line} />
              <VarsPanel frame={f} prev={prevF} />
            </div>
            <div className="stage">
              <PlayerBar pl={pl} count={frames.length} />
              <div className="note" aria-live="polite"><span className="step-no">{pl.i + 1}</span>{f.note}</div>
              <div className="panels">{panelsAt[pl.i].map((p, k) => <PanelView key={k} p={p} />)}</div>
            </div>
          </div>
          <div className="card result" style={{ marginTop: 14 }}>
            <span className="headline">{trace.headline}</span>
            {trace.metrics && Object.entries(trace.metrics).map(([k, v]) => <span key={k} className="metric">{k} <b>{String(v)}</b></span>)}
          </div>
          <div style={{ marginTop: 14 }}><StepTable trace={trace} i={pl.i} onJump={pl.jump} /></div>
        </>
      ) : !run.error && <div className="card empty-note">Preparing the first run…</div>}
    </>
  )
}

// ---------------------------------------------------------------- summary
function TeX({ src }: { src: string }) {
  const html = useMemo(() => katex.renderToString(src, { displayMode: true, throwOnError: false }), [src])
  return <div className="math" dangerouslySetInnerHTML={{ __html: html }} />
}

function Summary({ topic }: { topic: Topic }) {
  const progress = useStore(s => s.progress[topic.code]) ?? [false, false, false, false]
  const toggle = useStore(s => s.toggleCheck)
  return (
    <div className="summary">
      <article>
        <section><h3>Intuition</h3><p>{topic.intuition}</p></section>
        <section><h3>Why it exists</h3><p>{topic.why}</p></section>
        <section><h3>How it works</h3><ol>{topic.how.map((h, i) => <li key={i}>{h}</li>)}</ol></section>
        <section><h3>Concrete example</h3><p>{topic.example}</p></section>
        {topic.math && <section><h3>Maths</h3><TeX src={topic.math} /></section>}
        <section><h3>Python</h3><pre className="syntax"><code>{topic.syntax}</code></pre></section>
        <section><h3>Watch out</h3><p>{topic.pitfall}</p></section>
        <section><h3>Practise on your own</h3><p>{topic.practice}</p></section>
      </article>
      <aside className="card checklist">
        <h3>Finish this square</h3>
        {CHECKS.map((c, i) => (
          <label key={i}><input type="checkbox" checked={progress[i]} onChange={() => toggle(topic.code, i)} /> {c}</label>
        ))}
        <p className="hint" style={{ marginBottom: 0 }}>Saved in this browser. Four ticks turn the square gold on the board.</p>
      </aside>
    </div>
  )
}

// ---------------------------------------------------------------- complexity
function Complexity({ algo, params, trace }: { algo: Algo; params: Params; trace: Trace | null }) {
  const cx = algo.complexity
  const [pts, setPts] = useState<XY[]>([])
  const [state, setState] = useState<'idle' | 'running' | 'done' | 'error'>('idle')
  const [msg, setMsg] = useState('')
  useEffect(() => { setPts([]); setState('idle') }, [algo.id])
  const measure = () => {
    setPts([]); setState('running')
    const acc: XY[] = []
    engine.bench(algo.id, params, (n, ms) => { acc.push([n, ms]); setPts(acc.slice()) })
      .then(() => setState('done'))
      .catch((e: Error) => { setState('error'); setMsg(e.message) })
  }
  const can = cx.sizes.length > 0
  const last = pts[pts.length - 1]
  const k = last ? last[1] / Math.max(1e-9, cx.model(last[0])) : 0
  const model: XY[] = pts.length ? Array.from({ length: 40 }, (_, i) => { const n = cx.sizes[0] + (i / 39) * (cx.sizes[cx.sizes.length - 1] - cx.sizes[0]); return [n, k * cx.model(n)] as XY }) : []
  const yMax = Math.max(1, ...pts.map(p => p[1]), ...model.map(p => p[1])) * 1.1
  return (
    <div className="cx-grid">
      <div className="panel">
        {can ? (
          <>
            <div className="panel-title">Measured run time on this device vs the theoretical growth</div>
            <Plane p={{ kind: 'plane', x: [0, cx.sizes[cx.sizes.length - 1] * 1.05], y: [0, yMax], xLabel: 'input size n', yLabel: 'milliseconds', legend: [{ tone: 'accent', label: 'measured (median of 3)' }, { tone: 'muted', label: `theory ${cx.time} scaled to fit` }], paths: [{ pts: model, tone: 'muted', dash: true, w: 2 }, { pts: pts, tone: 'accent', w: 2.5 }], points: pts.map(([x, y]) => ({ x, y, c: -1, tone: 'accent' as const, r: 5 })) }} />
            <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
              <button className="btn primary" onClick={measure} disabled={state === 'running'}>{state === 'running' ? 'Measuring…' : pts.length ? 'Measure again' : 'Measure on this device'}</button>
              <span className={`status${state === 'error' ? ' err' : ''}`} style={{ marginLeft: 0 }}>{state === 'error' ? msg : state === 'running' ? 'Runs in the background worker, so the page stays responsive.' : state === 'done' ? 'Done. Points close to the dashed curve confirm the growth rate.' : `Sizes: ${cx.sizes.join(', ')}`}</span>
            </div>
            {pts.length > 0 && (
              <table className="tbl" style={{ marginTop: 10 }}>
                <thead><tr><th>n</th><th>measured ms</th><th>theory (scaled) ms</th></tr></thead>
                <tbody>{pts.map(([n, ms]) => <tr key={n}><td>{n}</td><td>{ms.toFixed(2)}</td><td>{(k * cx.model(n)).toFixed(2)}</td></tr>)}</tbody>
              </table>
            )}
          </>
        ) : <p className="hint" style={{ margin: 8 }}>This visualiser runs on a fixed teaching example, so a scaling benchmark would not mean much. The Big-O figures on the right still describe the real algorithm.</p>}
      </div>
      <div className="card cx-facts">
        <div><div className="k">Time</div><div className="bigo">{cx.time}</div></div>
        <div><div className="k">Space</div><div className="bigo">{cx.space}</div></div>
        {cx.note && <div><div className="k">Why</div><div>{cx.note}</div></div>}
        {trace && <div><div className="k">Your last run</div><div>{trace.frames.length} recorded steps, computed in {trace.ms.toFixed(1)} ms</div></div>}
      </div>
    </div>
  )
}
