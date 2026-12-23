import { useEffect, useMemo, useState, type ChangeEvent } from 'react'
import { Link } from 'react-router-dom'
import { MODULES, TOPICS } from '../content/topics'
import { decodeBackup, encodeBackup, useStore } from '../store'

const FILES = 'abcdefgh'
// Start loading the topic page code as soon as the pointer heads for a square.
let prefetched = false
const prefetch = () => { if (!prefetched) { prefetched = true; void import('./TopicPage') } }

/** Progress lives in this browser only, so let people carry it to another one. */
function Backup() {
  const progress = useStore(s => s.progress)
  const restore = useStore(s => s.restoreProgress)
  const [msg, setMsg] = useState('')
  const save = () => {
    const url = URL.createObjectURL(new Blob([encodeBackup(progress)], { type: 'application/json' }))
    Object.assign(document.createElement('a'), { href: url, download: 'ml-visualized-progress.json' }).click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  const load = async (e: ChangeEvent<HTMLInputElement>) => {
    const input = e.target, file = input.files?.[0]
    if (!file) return
    const p = decodeBackup(await file.text())
    if (p) restore(p)
    setMsg(p ? `Restored progress for ${Object.keys(p).length} topic(s).` : 'That file is not a progress backup.')
    input.value = ''
  }
  return (
    <div className="backup">
      <button className="btn ghost" onClick={save} disabled={!Object.keys(progress).length}>Back up progress</button>
      <label className="btn ghost">Restore progress<input className="sr-only" type="file" accept="application/json,.json" onChange={load} /></label>
      <span className="hint" role="status">{msg || 'Progress is saved in this browser only.'}</span>
    </div>
  )
}

export default function Board() {
  const progress = useStore(s => s.progress)
  const last = useStore(s => s.lastVisited)
  const [q, setQ] = useState('')
  useEffect(() => { document.title = 'ML Visualized' }, [])
  const match = useMemo(() => {
    const s = q.trim().toLowerCase()
    if (!s) return null
    return new Set(TOPICS.filter(t => `${t.code} ${t.title} ${t.syntax} ${t.intuition}`.toLowerCase().includes(s)).map(t => t.code))
  }, [q])

  return (
    <>
      <section className="hero">
        <div>
          <h1>Every ML topic, one square at a time.</h1>
          <p>85 squares, 8 files. Open a square to step through the algorithm line by line, watch it draw, measure its cost, and run it on your own data.</p>
        </div>
        <div className="hero-tools">
          <label className="sr-only" htmlFor="search">Find a topic</label>
          <input id="search" className="search" type="search" placeholder="Find a topic, e.g. lasso or M057" value={q} onChange={e => setQ(e.target.value)} />
          {last && <Link className="btn primary" to={`/t/${last}`}>Resume {last}</Link>}
        </div>
      </section>
      {match && <p className="hint" role="status" style={{ margin: '0 0 12px' }}>{match.size ? `${match.size} square${match.size === 1 ? '' : 's'} match "${q.trim()}". Others are dimmed.` : `No topic matches "${q.trim()}". Try a code like M057 or a word like tree.`}</p>}

      <div className="board" role="list" aria-label="Topic board">
        {MODULES.map((m, col) => {
          const ts = TOPICS.filter(t => t.module === m.id)
          return (
            <div className="file" key={m.id} role="listitem">
              <div className="file-head">
                <span className="f-letter">{FILES[col]}</span> <span className="f-count">{m.range}</span>
                <h2>{m.name}</h2>
                <span className="f-count">{ts.filter(t => progress[t.code]?.every(Boolean)).length} of {ts.length} finished</span>
              </div>
              <div className="file-squares">
                {ts.map((t, row) => {
                  const p = progress[t.code] ?? [false, false, false, false]
                  const done = p.every(Boolean)
                  const cls = ['square', (col + row) % 2 === 0 ? 'light' : 'dark', done ? 'done' : '', match && !match.has(t.code) ? 'dim' : ''].join(' ')
                  return (
                    <Link key={t.code} to={`/t/${t.code}`} className={cls} onMouseEnter={prefetch} onFocus={prefetch} onTouchStart={prefetch} aria-label={`${t.code} ${t.title}${done ? ', finished' : ''}`}>
                      <span className="s-code">{t.code}</span>
                      <span className="pips" aria-hidden="true">{p.map((on, i) => <i key={i} className={on ? 'on' : ''} />)}</span>
                      <span className="s-title">{t.title}</span>
                      {last === t.code && <span className="knight" title="Where you left off" aria-hidden="true">♞</span>}
                    </Link>
                  )
                })}
              </div>
            </div>
          )
        })}
      </div>
      <div className="board-legend">
        <span><span className="pips" style={{ display: 'inline-flex', gap: 3 }}><i style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--gold)', display: 'inline-block' }} /></span>One dot per step of the finish-a-topic checklist</span>
        <span><span style={{ color: 'var(--gold)' }}>♞</span>Where you left off</span>
        <span>Gold edge: all four steps done</span>
      </div>
      <Backup />
    </>
  )
}
