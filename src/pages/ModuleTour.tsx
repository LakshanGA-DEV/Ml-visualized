// The tour of one module: a grid of live panels, played one after another, with one shared code window below.
import { Fragment, useEffect, useMemo, useRef, useState, useSyncExternalStore, type CSSProperties } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { MODULE_NOTE } from '../content/showcase'
import { MODULE_HUES, MODULES, TOPICS, type Module, type Topic } from '../content/topics'
import type { LegendItem, Panel } from '../engine/types'
import { CodePanel, reducedMotion, usePlayerKeys, VarsPanel } from '../player/Player'
import { planFor, segments, type Plan, type Segment } from '../showcase/segments'
import { FAILED, LOADING, SPEEDS, Tour, type TourState } from '../showcase/tour'
import { Icon } from '../ui/icons'
import { PanelView } from '../viz/Panels'
import { Legend } from '../viz/Plane'
import { Superseded } from '../worker/client'

/** A panel is ready, not loaded yet (null) or failed (an error). */
export type Slot = Segment | Error | null
const isReady = (s: Slot): s is Segment => !!s && !(s instanceof Error)
export interface Stop { topic: Topic; plan: Plan }
export const stopsOf = (moduleId: string): Stop[] => TOPICS.filter(t => t.module === moduleId).map(topic => ({ topic, plan: planFor(topic.code) }))

/** Panels that keep the grid full: 12 and 8 in rows of four, 9 in rows of three, 10 as 3 + 4 + 3. */
export const wide = (i: number, n: number) => n === 9 || (n === 10 && (i < 3 || i > 6))

const titleOf = (p?: Panel) => (p && 'title' in p ? p.title : undefined)
const TITLE = 21 // line above a picture that has a title
function Picture({ seg, frame, height }: { seg: Segment; frame: number; height: number }) {
  const f = seg.frames[frame], titled = useMemo(() => [0, 1].map(k => seg.frames.some(g => titleOf(g.panels[k]))), [seg])
  if (!f.panels.length) return <p className="show-text">{f.note}</p> // nothing drawn yet at this step
  return <>{f.panels.map((p, k) => <div key={k} className={titled[k] && !titleOf(p) ? 'untitled' : undefined}><PanelView p={p} height={titled[k] ? height - TITLE : height} /></div>)}</>
}

function TourPanel({ stop, slot, active, s, index, height, big, onPick }: { stop: Stop; slot: Slot; active: boolean; s: TourState; index: number; height: number; big: boolean; onPick: () => void }) {
  const { topic, plan } = stop, { tour, algo } = plan, n = isReady(slot) ? slot.frames.length : 0, frame = active ? Math.min(s.frame, n - 1) : n - 1
  const share = active && n && !s.resting ? (frame + 1) / n : s.done[index] ? 1 : 0
  return (
    <article className={`show-tile${active ? ' on' : ''}${big ? ' big' : ''}`} id={`panel-${topic.code}`} aria-current={active ? 'step' : undefined}>
      <button className="show-pick" onClick={onPick} aria-label={`Play ${topic.code}, ${tour.label}`} />
      <h2><span>{topic.code}</span> · {tour.label}</h2>
      <div className={`show-pic p${tour.show?.length ?? 1}`} style={{ '--pic': `${height}px` } as CSSProperties}>
        {isReady(slot) ? <Picture seg={slot} frame={frame} height={height} />
          : slot ? <p className="show-text bad" role="alert"><b>This run failed.</b> {slot.message} The lesson and the visualizer still work.</p>
          : <div className="show-wait"><code>{topic.syntax}</code><span role={active ? 'status' : undefined}>{active ? <><i className="loading-bar" />Computing</> : 'Not played yet'}</span></div>}
      </div>
      <p className="show-cap">{tour.caption}</p>
      <span className="show-bar" role="progressbar" aria-label={`${topic.code}: part shown`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(100 * share)}><i style={{ transform: `scaleX(${share})` }} /></span>
      <footer>
        <Link to={`/learn/${topic.code}`} aria-label={`Open the lesson ${topic.code}`}>Lesson</Link>
        {active && <span className="show-now"><i aria-hidden="true" />{s.playing ? 'Playing' : s.ended ? 'Finished' : 'Paused'}</span>}
        <Link to={`/visualizer/${algo.id}`} aria-label={`Open the visualizer ${algo.name}`}>Visualizer <Icon name="arrow" size={13} w={2.4} /></Link>
      </footer>
    </article>
  )
}

export interface TourActions { toggle: () => void; previous: () => void; next: () => void; restart: () => void; pick: (i: number) => void; step: (d: number) => void; setSpeed: (s: number) => void }

/** Everything on the page, drawn from plain values. */
export function TourView({ mod, stops, slots, s, height, act }: { mod: Module; stops: Stop[]; slots: Slot[]; s: TourState; height: number; act: TourActions }) {
  const { topic, plan } = stops[s.at], { tour, algo, others } = plan, slot = slots[s.at], seg = isReady(slot) ? slot : null
  const i = seg ? Math.min(s.frame, seg.frames.length - 1) : 0, frame = seg?.frames[i], prev = seg?.frames[i - 1]
  const m = MODULES.indexOf(mod), next = MODULES[m + 1]
  const legend: LegendItem[] = (frame?.panels ?? []).flatMap(p => ('legend' in p && p.legend && p.legend.length > 1 ? p.legend : [])).filter((l, k, all) => all.findIndex(q => q.label === l.label) === k)
  const metrics = Object.entries(seg?.metrics ?? {}).slice(0, 4)
  const show = (id: string, block: ScrollLogicalPosition = 'center') => document.getElementById(id)?.scrollIntoView({ block, behavior: reducedMotion() ? 'auto' : 'smooth' })
  return (
    <div className={`showcase h-${MODULE_HUES[m]}`}>
      <div className="page-title with-side">
        <div><p className="crumbs"><Link to="/showcase">Concept tours</Link> <span>/</span> {mod.id}</p><h1>{mod.name}</h1><p>{mod.blurb} {stops.length} topics, {mod.range}.</p></div>
        <nav className="show-jump" aria-label="Modules">{MODULES.map(x => <Link key={x.id} to={`/showcase/${x.id}`} className="chip" aria-current={x === mod ? 'page' : undefined} title={x.name}>{x.id}</Link>)}</nav>
      </div>

      <section className="show-grid" aria-label={`${stops.length} topics`}>
        {stops.map((x, k) => <TourPanel key={x.topic.code} stop={x} slot={slots[k]} active={k === s.at} s={s} index={k} height={height} big={wide(k, stops.length)} onPick={() => act.pick(k)} />)}
      </section>

      <div className="show-dock">
        <div className="show-controls" role="group" aria-label="Tour controls">
          <button className="btn icon" onClick={act.previous} disabled={s.at === 0} aria-label="Previous topic" title="Previous topic"><Icon name="previous" size={18} /></button>
          <button className="btn primary play" onClick={act.toggle} title="Space"><Icon name={s.playing ? 'pause' : 'start'} size={18} />{s.playing ? 'Pause' : 'Play'}</button>
          <button className="btn icon" onClick={act.next} disabled={s.at === stops.length - 1} aria-label="Next topic" title="Next topic"><Icon name="next" size={18} /></button>
          <button className="btn icon" onClick={act.restart} aria-label="Restart module" title="Restart module"><Icon name="refresh" size={18} w={2} /></button>
          <button className="show-where" onClick={() => show(`panel-${topic.code}`)} title="Show this panel"><small><span>{topic.code}, </span>{s.at + 1} of {stops.length}</small><b>{tour.label}</b></button>
          <button className="btn ghost show-tocode" onClick={() => show('tour-code', 'start')}><Icon name="code" size={18} />Code</button>
          <select value={s.speed} onChange={e => act.setSpeed(+e.target.value)} aria-label="Tour speed">{SPEEDS.map(v => <option key={v} value={v}>{v}×</option>)}</select>
        </div>
        <div className="show-say">{s.ended
          ? <p className="show-note show-end" role="status"><b>{mod.name} is finished.</b> {next ? <Link className="btn primary sm" to={`/showcase/${next.id}`}>Next module: {next.id} {next.name} <Icon name="arrow" size={15} w={2.2} /></Link> : <Link className="btn primary sm" to="/showcase">That was the last module. See all tours</Link>}</p>
          : <p className="show-note" aria-live={s.playing ? 'off' : 'polite'}>{frame ? frame.note : slot ? 'This run failed. The tour moves on to the next topic.' : 'Computing this run.'}</p>}
        {!s.ended && legend.length > 0 && <Legend items={legend} />}</div>
      </div>

      <section className="show-window stage" id="tour-code" aria-label={`Code of ${tour.label}`}>
        <div className="stage-head">
          <h2><span className="l-code">{topic.code}</span> {topic.title}</h2>
          {seg && <div className="show-steps" role="group" aria-label="Steps of this topic">
            <button className="btn icon sm" onClick={() => act.step(-1)} disabled={i === 0} aria-label="Previous step" title="Previous step (←)"><Icon name="back" size={16} w={2.4} /></button>
            <span>step {seg.steps[i] + 1} of {seg.total}</span>
            <button className="btn icon sm" onClick={() => act.step(1)} disabled={i === seg.frames.length - 1} aria-label="Next step" title="Next step (→)"><Icon name="forward" size={16} w={2.4} /></button>
          </div>}
        </div>
        {seg && frame ? <>
          <p className="show-result"><span>{seg.partial ? 'Result of the full run' : 'Result'}</span> <b>{seg.headline}</b>{metrics.map(([k, v]) => <Fragment key={k}> <em>{k} <b>{v}</b></em></Fragment>)}</p>
          <div className="show-code"><CodePanel code={seg.code} line={frame.line} prevLine={prev?.line} /><VarsPanel frame={frame} prev={prev} /></div>
        </> : <p className="stage-wait">{slot ? <span>There is no code to show, because this run failed.</span> : 'Computing the first steps.'}</p>}
        <aside className="show-honest"><b>Honest note</b><p>{tour.note}</p></aside>
        <div className="show-links">
          <Link className="btn sm" to={`/learn/${topic.code}`}><Icon name="book" size={16} />Read the lesson</Link>
          <Link className="btn sm" to={`/visualizer/${algo.id}`}><Icon name="play" size={16} />Open {algo.name}</Link>
          {others.length > 0 && <span className="chips"><span className="muted">Also about this topic:</span>{others.map(a => <Link key={a.id} className="chip" to={`/visualizer/${a.id}`}>{a.name}</Link>)}</span>}
        </div>
      </section>
      <p className="show-module-note">{MODULE_NOTE}</p>
    </div>
  )
}

/** Picture height: rows stay compact on a laptop, and a phone gets a larger picture. */
const pictureHeight = () => (typeof window === 'undefined' ? 190 : window.innerWidth <= 760 ? 216 : Math.round(Math.max(172, Math.min(236, window.innerHeight * 0.215))))
function usePictureHeight() {
  const [h, setH] = useState(pictureHeight)
  useEffect(() => { const f = () => setH(pictureHeight()); window.addEventListener('resize', f); return () => window.removeEventListener('resize', f) }, [])
  return h
}

let lastSpeed = 1 // kept while you move from module to module

function Player({ mod, start }: { mod: Module; start: number }) {
  const stops = useMemo(() => stopsOf(mod.id), [mod]), [calm] = useState(() => !!reducedMotion())
  const [tour] = useState(() => new Tour(stops.length, calm, start, lastSpeed)), s = useSyncExternalStore(tour.subscribe, tour.get, tour.get)
  const [slots, setSlots] = useState<Slot[]>(() => stops.map(x => segments.peek(x.topic.code) ?? null)), latest = useRef(slots)
  const height = usePictureHeight(), waiting = useRef(new Map<string, AbortController>())

  useEffect(() => { document.title = `${mod.name} tour | ML Visualizer`; lastSpeed = s.speed }, [mod, s.speed])
  useEffect(() => {
    latest.current.forEach((x, k) => { if (isReady(x)) tour.setSteps(k, x.frames.length) })
    tour.start()
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)'), f = () => tour.setCalm(mq.matches), line = waiting.current
    mq.addEventListener('change', f)
    return () => { tour.stop(); mq.removeEventListener('change', f); line.forEach(c => c.abort()); line.clear() }
  }, [tour])

  // Load the active topic first, then only the next one. With reduced motion every panel shows its final picture, so the rest follow one by one.
  useEffect(() => {
    const wanted = [s.at, s.at + 1, ...(s.resting ? stops.keys() : [])].filter(k => k < stops.length), codes = new Set(wanted.map(k => stops[k].topic.code)), line = waiting.current
    line.forEach((c, code) => { if (!codes.has(code)) { c.abort(); line.delete(code) } })
    const put = (k: number, v: Slot) => { latest.current = latest.current.map((x, j) => (j === k ? v : x)); setSlots(latest.current); tour.setSteps(k, isReady(v) ? v.frames.length : v ? FAILED : LOADING) }
    for (const k of wanted) {
      const code = stops[k].topic.code
      if (line.has(code) || isReady(latest.current[k]) || (latest.current[k] && k !== s.at)) continue
      const stop = new AbortController()
      line.set(code, stop)
      if (latest.current[k]) put(k, null) // it failed before: try again
      segments.load(code, stop.signal).then(seg => { if (!stop.signal.aborted) put(k, seg) }, (e: Error) => { if (!stop.signal.aborted && !(e instanceof Superseded)) put(k, e) }).finally(() => { if (line.get(code) === stop) line.delete(code) })
    }
  }, [s.at, s.resting, stops, tour])

  // The address follows the tour, and a link to another topic of this module moves the tour.
  const [sp, setSp] = useSearchParams(), asked = sp.get('topic'), now = stops[s.at].topic.code
  useEffect(() => { const k = stops.findIndex(x => x.topic.code === asked?.toUpperCase()); if (k >= 0 && k !== tour.get().at) tour.go(k) }, [asked, stops, tour])
  const address = useRef({ asked, setSp }) // read, not watched: only a new topic rewrites the address
  useEffect(() => { address.current = { asked, setSp } })
  useEffect(() => { const a = address.current; if (a.asked?.toUpperCase() !== now) a.setSp({ topic: now }, { replace: true }) }, [now])
  useFollow(now, start > 0)

  const keys = useMemo(() => ({ toggle: tour.toggle, step: tour.step, jump: tour.jump }), [tour]), slot = slots[s.at]
  usePlayerKeys(keys, isReady(slot) ? slot.frames.length : 0, isReady(slot))
  return <TourView mod={mod} stops={stops} slots={slots} s={s} height={height} act={tour} />
}

/** Keep the active panel in view, but only while you are watching the grid. Reading the code is never interrupted. */
function useFollow(code: string, atStart: boolean) {
  const before = useRef<string | null>(atStart ? code : null)
  useEffect(() => {
    const el = document.getElementById(`panel-${code}`), old = before.current ? document.getElementById(`panel-${before.current}`) : null
    before.current = code
    if (!el || !old) return
    if (old === el) { const t = window.setTimeout(() => el.scrollIntoView({ block: 'center' }), 60); return () => window.clearTimeout(t) } // opened by a link: after the page itself has scrolled to the top
    const a = old.getBoundingClientRect(), b = el.getBoundingClientRect(), H = window.innerHeight, watching = a.bottom > 90 && a.top < H - 150
    if (watching && (b.top < 84 || b.bottom > H - 150)) el.scrollIntoView({ block: 'center', behavior: reducedMotion() ? 'auto' : 'smooth' })
  }, [code])
}

export default function ModuleTour() {
  const { moduleId = '' } = useParams(), [sp] = useSearchParams(), asked = sp.get('topic')
  const mod = MODULES.find(m => m.id === moduleId.toUpperCase()), topics = TOPICS.filter(t => t.module === mod?.id), at = asked ? topics.findIndex(t => t.code === asked.toUpperCase()) : 0
  if (!mod) return <div className="page-title"><h1>No module called {moduleId}</h1><p><Link className="btn" to="/showcase">See all concept tours</Link></p></div>
  if (at < 0) return <div className="page-title"><h1>No topic called {asked} in {mod.name}</h1><p>This module has {mod.range}.</p><p className="row-gap wrap"><Link className="btn" to={`/showcase/${mod.id}`}>Start the {mod.name} tour</Link><Link className="btn" to="/showcase">See all concept tours</Link></p></div>
  return <Player key={mod.id} mod={mod} start={at} />
}
