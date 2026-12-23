import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import DataEditor from '../components/DataEditor'
import { MODULES, TOPICS, TOPIC_BY_CODE, type Topic } from '../content/topics'
import { algosForTopic, defaultParams, sanitizeParams, specsFor } from '../engine/registry'
import type { Algo, AnyData, Frame, ParamSpec, Params, Trace, XY } from '../engine/types'
import { CodePanel, PlayerBar, StepTable, VarsPanel, stickyPanels, usePlayer, usePlayerKeys } from '../player/Player'
import { CHECKS, useStore } from '../store'
import { PanelView } from '../viz/Panels'
import Plane from '../viz/Plane'
import { benchEngine, engine, Superseded } from '../worker/client'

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

  // A shared link carries settings in ?p=…; apply them once, then tidy the URL.
  const setParams = useStore(s => s.setParams)
  const setPreset = useStore(s => s.setPreset)
  useEffect(() => {
    const raw = sp.get('p')
    if (!raw) return
    const decoded = decodeSettings(raw)
    if (decoded) {
      const { $preset, $seed, ...params } = decoded
      if (algo.presets.some(p => p.id === $preset)) setPreset(algo.id, String($preset))
      if (Number.isInteger($seed)) run.setSeed(Number($seed))
      setParams(algo.id, params) // cleaned against the data before every run
    }
    const n = new URLSearchParams(sp); n.delete('p'); setSp(n, { replace: true })
  }, [algo.id, sp.get('p')]) // eslint-disable-line react-hooks/exhaustive-deps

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
      <div className="tabs" role="tablist" aria-label="Topic views" onKeyDown={e => {
        if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return
        const k = TABS.findIndex(t => t.id === tab), n = TABS[(k + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length]
        set('tab', n.id)
        requestAnimationFrame(() => document.getElementById(`tab-${n.id}`)?.focus())
      }}>
        {TABS.map(t => <button key={t.id} id={`tab-${t.id}`} role="tab" className="tab" aria-selected={tab === t.id} aria-controls="topic-panel" tabIndex={tab === t.id ? 0 : -1} onClick={() => set('tab', t.id)}>{t.label}</button>)}
      </div>
      {algos.length > 1 && (
        <div className="algo-pick">
          <label htmlFor="algo-pick">This topic has {algos.length} visualisers</label>
          <select id="algo-pick" value={algo.id} onChange={e => set('algo', e.target.value)}>
            {algos.map(a => <option key={a.id} value={a.id}>{a.name}</option>)}
          </select>
        </div>
      )}
      <div id="topic-panel" role="tabpanel" aria-labelledby={`tab-${tab}`}>
        {tab === 'visualize' && <Visualize algo={algo} run={run} />}
        {tab === 'summary' && <Summary topic={topic} />}
        {tab === 'complexity' && <Complexity key={algo.id} algo={algo} params={run.params} trace={run.trace} />}
        {tab === 'data' && <DataEditor key={algo.id} algo={algo} current={run.data} onUse={d => { run.applyCustom(d); set('tab', 'visualize') }} />}
      </div>
    </>
  )
}

// ---------------------------------------------------------------- sharing
const encodeSettings = (p: Params) => btoa(String.fromCharCode(...new TextEncoder().encode(JSON.stringify(p)))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
function decodeSettings(s: string): Params | null {
  try {
    const v = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0))))
    return v && typeof v === 'object' && !Array.isArray(v) ? (v as Params) : null
  } catch { return null }
}

/** The link carries the settings plus the example and sample shown; your own data never leaves the browser. */
function ShareButton({ algo, run }: { algo: Algo; run: Run }) {
  const [done, setDone] = useState<'idle' | 'copied' | 'failed'>('idle')
  const copy = async () => {
    const url = new URL(window.location.href)
    const hash = new URLSearchParams(url.hash.split('?')[1] ?? '')
    hash.set('algo', algo.id); hash.set('tab', 'visualize'); hash.set('p', encodeSettings({ ...run.params, ...(run.usingCustom ? {} : { $preset: run.presetId ?? '', $seed: run.seed }) }))
    url.hash = `${url.hash.split('?')[0]}?${hash.toString()}`
    try { await navigator.clipboard.writeText(url.toString()); setDone('copied') } catch { setDone('failed') }
    setTimeout(() => setDone('idle'), 2200)
  }
  return <button className="btn ghost" onClick={copy}>{done === 'copied' ? 'Link copied' : done === 'failed' ? 'Copy failed: use the address bar' : 'Copy link to these settings'}</button>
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
  const preset = algo.presets.find(p => p.id === presetId) ?? algo.presets[0]
  const usingCustom = presetId === 'custom' && custom !== undefined
  const data: AnyData = useMemo(() => (usingCustom ? custom : preset?.make(seed) ?? null), [usingCustom, custom, preset, seed])
  const specs = useMemo(() => specsFor(algo, data), [algo, data])
  const params: Params = useMemo(() => sanitizeParams(algo, saved ?? {}, data), [algo, saved, data])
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
        .catch((e: Error) => { if (!(e instanceof Superseded) && id === latest.current) setError(e.message) })
        .finally(() => { if (id === latest.current) setBusy(false) })
    }, 180)
    return () => window.clearTimeout(t)
  }, [algo.id, data, params, seed])

  return {
    algo, params, specs, data, trace, busy, error, seed, usingCustom, hasCustom: custom !== undefined, presetId: usingCustom ? 'custom' : preset?.id,
    setParam: (k: string, v: number | string) => setParamsStore(algo.id, { ...params, [k]: v }),
    resetParams: () => setParamsStore(algo.id, defaultParams(algo)),
    choosePreset: (id: string) => setPreset(algo.id, id),
    newSample: () => setSeed(s => s + 1),
    setSeed,
    applyCustom: (d: AnyData) => setCustom(algo.id, d),
    clearCustom: () => setCustom(algo.id, undefined),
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
const NO_FRAMES: Frame[] = []
function Visualize({ algo, run }: { algo: Algo; run: Run }) {
  const trace = run.trace && run.trace.algoId === algo.id ? run.trace : null
  const frames = trace?.frames ?? NO_FRAMES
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
              {run.hasCustom && <option value="custom">Your data</option>}
            </select>
          </div>
        )}
        {run.usingCustom && <button className="btn ghost" onClick={run.clearCustom}>Forget my data</button>}
        {algo.data !== 'none' && !run.usingCustom && algo.data !== 'grid' && algo.data !== 'transactions' && <button className="btn" onClick={run.newSample}>New sample</button>}
        {run.specs.map(s => <Field key={s.key} s={s} value={run.params[s.key]} onChange={v => run.setParam(s.key, v)} />)}
        {algo.params.length > 0 && <button className="btn ghost" onClick={run.resetParams}>Reset settings</button>}
        {(algo.params.length > 0 || algo.data !== 'none') && <ShareButton algo={algo} run={run} />}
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
              <div className="note" aria-live={pl.playing ? 'off' : 'polite'}><span className="step-no">{pl.i + 1}</span>{f.note}</div>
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
const LazyTeX = lazy(() => import('../components/TeX'))
function TeX({ src }: { src: string }) {
  return <Suspense fallback={<pre className="math mono" style={{ margin: 0 }}>{src}</pre>}><LazyTeX src={src} /></Suspense>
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
  const measure = () => {
    setPts([]); setState('running')
    const acc: XY[] = []
    benchEngine.bench(algo.id, params, (n, ms) => { acc.push([n, ms]); setPts(acc.slice()) })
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
