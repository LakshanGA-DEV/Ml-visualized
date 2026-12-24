import { Fragment, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import type { Frame, Panel, Trace } from '../engine/types'
import { saveFile } from '../run'
import { useStore } from '../store'

export const reducedMotion = () => typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches

export function usePlayer(count: number, resetKey?: unknown, autoplay = true) {
  const [i, setI] = useState(0)
  const [playing, setPlaying] = useState(false)
  const speed = useStore(s => s.speed) // frames per second, remembered between visits
  const setSpeed = useStore(s => s.setSpeed)
  // If you were looking at the final result when settings changed, stay on the final result;
  // otherwise restart (autoplay unless the user prefers reduced motion).
  const snap = useRef({ i: 0, playing: false, count: 0 }) // state as of the previous render
  useEffect(() => {
    const s = snap.current
    if (!s.playing && s.count > 1 && s.i >= s.count - 1) { setI(Math.max(0, count - 1)); setPlaying(false) }
    else { setI(0); setPlaying(autoplay && count > 1 && !reducedMotion()) }
  }, [count, resetKey, autoplay])
  useEffect(() => { snap.current = { i, playing, count } })
  useEffect(() => {
    if (!playing) return
    if (i >= count - 1) { setPlaying(false); return }
    const t = window.setTimeout(() => setI(v => Math.min(count - 1, v + 1)), 1000 / speed)
    return () => window.clearTimeout(t)
  }, [playing, i, count, speed])
  const step = useCallback((d: number) => { setPlaying(false); setI(v => Math.max(0, Math.min(count - 1, v + d))) }, [count])
  const toggle = useCallback(() => setPlaying(pl => { if (!pl && i >= count - 1) setI(0); return !pl }), [i, count])
  const jump = useCallback((v: number) => { setPlaying(false); setI(Math.max(0, Math.min(count - 1, v))) }, [count])
  return { i, playing, speed, setSpeed, step, toggle, jump }
}
export type PlayerState = ReturnType<typeof usePlayer>

/** Keyboard: space play/pause, arrows step, Home/End jump. Ignored while typing. */
export function usePlayerKeys(pl: Pick<PlayerState, 'toggle' | 'step' | 'jump'>, count: number, on = true) {
  useEffect(() => {
    if (!on) return
    const h = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return // leave browser shortcuts such as Cmd+← or Alt+← alone
      const t = e.target as HTMLElement
      if (t.closest('input, textarea, select, [contenteditable], [role=tab], dialog, .popover')) return
      if (e.key === ' ' && !t.closest('button, a, tr')) { e.preventDefault(); pl.toggle() }
      else if (e.key === 'ArrowRight') { e.preventDefault(); pl.step(1) }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); pl.step(-1) }
      else if (e.key === 'Home') { e.preventDefault(); pl.jump(0) }
      else if (e.key === 'End') { e.preventDefault(); pl.jump(count - 1) }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [pl, count, on])
}

const Glyph = ({ d }: { d: string }) => <svg width="18" height="18" viewBox="0 0 18 18" fill="currentColor" aria-hidden="true"><path d={d} /></svg>
const G = { first: 'M3 3h2.200v12H3zM15 3v12L6.200 9z', back: 'M13 3v12L4 9z', play: 'M5 2.800v12.400L15.200 9z', pause: 'M4.200 3h3.400v12H4.200zM10.400 3h3.400v12h-3.400z', next: 'M5 3v12l9-6z', last: 'M12.800 3H15v12h-2.200zM3 3v12l8.800-6z' }
export function PlayerBar({ pl, count }: { pl: PlayerState; count: number }) {
  return (
    <div className="player" role="group" aria-label="Playback controls">
      <button className="btn icon" onClick={() => pl.jump(0)} aria-label="First step" title="First step (Home)" disabled={pl.i === 0}><Glyph d={G.first} /></button>
      <button className="btn icon" onClick={() => pl.step(-1)} aria-label="Previous step" title="Previous step (←)" disabled={pl.i === 0}><Glyph d={G.back} /></button>
      <button className="btn primary play" onClick={pl.toggle} title="Space"><Glyph d={pl.playing ? G.pause : G.play} />{pl.playing ? 'Pause' : 'Play'}</button>
      <button className="btn icon" onClick={() => pl.step(1)} aria-label="Next step" title="Next step (→)" disabled={pl.i >= count - 1}><Glyph d={G.next} /></button>
      <button className="btn icon" onClick={() => pl.jump(count - 1)} aria-label="Last step" title="Last step (End)" disabled={pl.i >= count - 1}><Glyph d={G.last} /></button>
      <input className="scrub" type="range" min={0} max={Math.max(0, count - 1)} value={pl.i} style={{ '--v': `${count > 1 ? (100 * pl.i) / (count - 1) : 0}%` } as CSSProperties} onChange={e => pl.jump(+e.target.value)} aria-label="Scrub through steps" />
      <span className="count">{pl.i + 1} / {count}</span>
      <select value={pl.speed} onChange={e => pl.setSpeed(+e.target.value)} aria-label="Playback speed">
        {[0.5, 1, 2, 4, 8, 16].map(s => <option key={s} value={s}>{s} step{s === 1 ? '' : 's'}/s</option>)}
      </select>
    </div>
  )
}

const KW = /\b(def|for|in|if|else|elif|while|return|break|continue|and|or|not|import|from|as|assert|lambda)\b/g
function codeLine(src: string) {
  const hash = src.indexOf('#')
  const body = hash >= 0 ? src.slice(0, hash) : src
  const cm = hash >= 0 ? src.slice(hash) : ''
  const parts: (string | { kw: string })[] = []
  let last = 0
  body.replace(KW, (m, _g, off: number) => { parts.push(body.slice(last, off), { kw: m }); last = off + m.length; return m })
  parts.push(body.slice(last))
  return (
    <>
      {parts.map((p, k) => (typeof p === 'string' ? <Fragment key={k}>{p}</Fragment> : <span key={k} className="kw">{p.kw}</span>))}
      {cm && <span className="cm">{cm}</span>}
    </>
  )
}

export function CodePanel({ code, line, prevLine }: { code: string[]; line: number; prevLine?: number }) {
  // No scrollIntoView here: it scrolls the whole window on phones and makes playback jump.
  return (
    <div className="card">
      <div className="card-title"><b>Code</b><span>gold = the line running now</span></div>
      <div className="code" role="list" aria-label="Algorithm code">
        {code.map((l, k) => (
          <div key={k} role="listitem" className={`code-line${k + 1 === line ? ' cur' : ''}${k + 1 === prevLine && prevLine !== line ? ' prev' : ''}`} aria-current={k + 1 === line ? 'step' : undefined}>
            <span className="mk" aria-hidden="true">{k + 1 === line ? '➜' : k + 1 === prevLine && prevLine !== line ? '·' : ''}</span>
            <span className="ln">{k + 1}</span>
            <span>{codeLine(l)}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

export function VarsPanel({ frame, prev }: { frame?: Frame; prev?: Frame }) {
  const vars = frame?.vars ?? {}
  const keys = Object.keys(vars)
  return (
    <div className="card">
      <div className="card-title"><b>Variables</b><span>gold = changed this step</span></div>
      {keys.length ? (
        <table className="vars"><tbody>
          {keys.map(k => <tr key={k} className={prev?.vars?.[k] !== vars[k] ? 'changed' : ''}><td>{k}</td><td>{String(vars[k])}</td></tr>)}
        </tbody></table>
      ) : <div className="empty-note">No variables change on this step.</div>}
    </div>
  )
}

/** Rows recorded so far, with the most recent highlighted. Click a row to jump to its step. */
export function StepTable({ trace, i, onJump }: { trace: Trace; i: number; onJump: (f: number) => void }) {
  const rows = useMemo(() => trace.frames.map((f, k) => ({ f, k })).filter(x => x.f.row), [trace])
  const visible = rows.filter(r => r.k <= i)
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => { const el = ref.current; if (el) el.scrollTop = el.scrollHeight }, [visible.length])
  if (!trace.columns || !rows.length) return null
  return (
    <div className="card">
      <div className="card-title">
        <b>Step table</b>
        <span className="row-gap">
          {visible.length} of {rows.length} rows so far; click a row to jump there
          <button className="btn ghost sm" onClick={() => downloadCSV(trace)}>Download CSV</button>
        </span>
      </div>
      <div className="tbl-wrap" ref={ref} tabIndex={0} role="region" aria-label="Step table">
        <table className="tbl">
          <thead><tr>{trace.columns.map(c => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>
            {visible.map((r, n) => (
              <tr key={r.k} className={`click${n === visible.length - 1 ? ' hi' : ''}`} tabIndex={0} aria-label={`Row ${n + 1}, jump to step ${r.k + 1}`} onClick={() => onJump(r.k)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onJump(r.k) } }}>
                {r.f.row!.map((v, j) => <td key={j}>{String(v)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function downloadCSV(trace: Trace) {
  const esc = (v: unknown) => { const s = String(v); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s }
  const lines = [trace.columns ?? [], ...trace.frames.filter(f => f.row).map(f => f.row ?? [])].map(r => r.map(esc).join(','))
  saveFile(`${trace.algoId}-steps.csv`, lines.join('\n'), 'text/csv')
}

/** Frames may omit panels to mean "keep showing the previous picture". */
export function stickyPanels(frames: Frame[]): Panel[][] {
  const out: Panel[][] = []
  let last: Panel[] = []
  for (const f of frames) { if (f.panels.length) last = f.panels; out.push(last) }
  return out
}
