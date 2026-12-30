// The frame around every page: sidebar, search, quick commands, review reminders and the progress ring.
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'
import { Link, NavLink, useLocation, useNavigate } from 'react-router-dom'
import { ALGO_INFO, FAMILIES } from '../content/families'
import { TOPIC_BY_CODE, TOPICS } from '../content/topics'
import { ALGOS } from '../engine/registry'
import { doneCount, dueCodes, streak, topicProgress, useStore } from '../store'
import { Icon, Logo } from './icons'
import Waves from './Waves'

export const NAV = [
  { to: '/', label: 'Home', icon: 'home' }, { to: '/algorithms', label: 'Algorithms', icon: 'layers' }, { to: '/visualizer', label: 'Visualizer', icon: 'play' },
  { to: '/datasets', label: 'Datasets', icon: 'data' }, { to: '/experiments', label: 'Experiments', icon: 'flask' }, { to: '/learn', label: 'Learn', icon: 'book' }, { to: '/notebook', label: 'Notebook', icon: 'code' },
]
export interface Hit { to: string; title: string; hint: string; icon: string }
const PAGES: Hit[] = [...NAV.map(n => ({ to: n.to, title: n.label, hint: 'Page', icon: n.icon })), { to: '/progress', title: 'Progress tracker', hint: 'Page', icon: 'target' }, { to: '/showcase', title: 'Concept tours', hint: 'Page', icon: 'sparkle' }]
const INDEX: (Hit & { text: string })[] = [
  ...PAGES.map(p => ({ ...p, text: p.title.toLowerCase() })),
  ...TOPICS.map(t => ({ to: `/learn/${t.code}`, title: t.title, hint: `Lesson ${t.code}`, icon: 'book', text: `${t.code} ${t.title} ${t.syntax} ${t.intuition}`.toLowerCase() })),
  ...ALGOS.map(a => ({ to: `/visualizer/${a.id}`, title: a.name, hint: 'Visualizer', icon: 'play', text: `${a.name} ${a.id} ${ALGO_INFO[a.id]?.family ?? ''} ${ALGO_INFO[a.id]?.blurb ?? ''}`.toLowerCase() })),
  ...FAMILIES.map(f => ({ to: `/algorithms?family=${encodeURIComponent(f.name)}`, title: f.name, hint: 'Family', icon: 'layers', text: `${f.name} ${f.blurb}`.toLowerCase() })),
]
/** Every word has to appear somewhere; matches in the title and at its start come first. */
export function search(q: string, limit = 9): Hit[] {
  const words = q.trim().toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return []
  return INDEX.map(h => { const t = h.title.toLowerCase(); let s = 0; for (const w of words) { if (!h.text.includes(w)) return { h, s: -1 }; s += t.startsWith(w) ? 5 : t.split(/[^a-z0-9]+/).some(x => x.startsWith(w)) ? 3 : t.includes(w) ? 2 : h.hint.toLowerCase().includes(w) ? 4 : 0.5 } return { h, s } })
    .filter(x => x.s > 0).sort((a, b) => b.s - a.s).slice(0, limit).map(x => x.h)
}

function Results({ hits, active, id, onPick, onHover }: { hits: Hit[]; active: number; id: string; onPick: (h: Hit) => void; onHover: (i: number) => void }) {
  return (
    <div className="results" id={id} role="listbox" aria-label="Results">
      {hits.map((h, i) => (
        <div key={`${h.to}${h.hint}`} className={`hit${i === active ? ' on' : ''}`} id={`${id}-${i}`} role="option" aria-selected={i === active} onMouseEnter={() => onHover(i)} onMouseDown={e => { e.preventDefault(); onPick(h) }}>
          <Icon name={h.icon} size={18} /><span>{h.title}</span><small>{h.hint}</small>
        </div>
      ))}
    </div>
  )
}
function useResults(hits: Hit[], go: (h: Hit) => void) {
  const [active, setActive] = useState(0)
  useEffect(() => setActive(0), [hits])
  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); if (hits.length) setActive(a => (a + (e.key === 'ArrowDown' ? 1 : hits.length - 1)) % hits.length) }
    if (e.key === 'Enter' && hits[active]) { e.preventDefault(); go(hits[active]) }
  }
  return { active, setActive, onKey }
}

function SearchBox() {
  const [q, setQ] = useState(''), [open, setOpen] = useState(false), nav = useNavigate(), input = useRef<HTMLInputElement>(null)
  const hits = useMemo(() => search(q), [q])
  const go = (h: Hit) => { nav(h.to); setQ(''); setOpen(false); input.current?.blur() }
  const r = useResults(hits, go), show = open && q.trim().length > 0
  useEffect(() => {
    const h = (e: globalThis.KeyboardEvent) => { if (e.key === '/' && !(e.target as HTMLElement).closest('input, textarea, select')) { e.preventDefault(); input.current?.focus() } }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [])
  return (
    <div className="searchbox">
      <Icon name="search" size={25} w={2.1} />
      <input ref={input} type="search" value={q} placeholder="Search algorithms, concepts, or experiments..." aria-label="Search algorithms, concepts, or experiments" role="combobox" aria-expanded={show} aria-controls="search-results" aria-activedescendant={show && hits.length ? `search-results-${r.active}` : undefined}
        onChange={e => { setQ(e.target.value); setOpen(true) }} onFocus={() => setOpen(true)} onBlur={() => setOpen(false)} onKeyDown={e => { r.onKey(e); if (e.key === 'Escape') { setQ(''); setOpen(false) } }} />
      {show && (hits.length ? <Results hits={hits} active={r.active} id="search-results" onPick={go} onHover={r.setActive} /> : <div className="results none" role="status">Nothing matches “{q.trim()}”. Try a code like M057 or a word like tree.</div>)}
    </div>
  )
}

function Commands({ onClose }: { onClose: () => void }) {
  const nav = useNavigate(), ref = useRef<HTMLDialogElement>(null), [q, setQ] = useState(''), [rnd] = useState(() => TOPICS[Math.floor(Math.random() * TOPICS.length)])
  const last = useStore(s => s.lastVisited), progress = useStore(s => s.progress), study = useStore(s => s.study)
  const hits = useMemo(() => {
    const next = TOPICS.find(t => topicProgress(progress[t.code], study[t.code]).status !== 'mastered'), due = dueCodes(study)[0]
    const quick: Hit[] = [
      ...(last ? [{ to: `/learn/${last}`, title: `Continue ${last} ${TOPIC_BY_CODE[last]?.title ?? ''}`, hint: 'Resume', icon: 'arrow' }] : []),
      ...(due ? [{ to: `/learn/${due}#quiz`, title: `Review ${due} ${TOPIC_BY_CODE[due].title}`, hint: 'Due', icon: 'repeat' }] : []),
      ...(next ? [{ to: `/learn/${next.code}`, title: `Next unfinished: ${next.code} ${next.title}`, hint: 'Study', icon: 'target' }] : []),
      { to: `/learn/${rnd.code}#quiz`, title: `Random quiz: ${rnd.title}`, hint: 'Surprise', icon: 'sparkle' }, ...PAGES,
    ]
    return q.trim() ? search(q) : quick
  }, [q, last, progress, study, rnd])
  const go = (h: Hit) => { onClose(); nav(h.to) }
  const r = useResults(hits, go)
  useEffect(() => { ref.current?.showModal() }, [])
  return (
    <dialog ref={ref} className="commands" aria-label="Quick commands" onClose={onClose} onClick={e => { if (e.target === ref.current) onClose() }}>
      <div className="cmd-line"><Icon name="terminal" /><input autoFocus value={q} aria-label="Type a command or a topic" placeholder="Type a command or a topic" aria-controls="cmd-results" aria-activedescendant={hits.length ? `cmd-results-${r.active}` : undefined} onChange={e => setQ(e.target.value)} onKeyDown={r.onKey} /><kbd>Esc</kbd></div>
      {hits.length ? <Results hits={hits} active={r.active} id="cmd-results" onPick={go} onHover={r.setActive} /> : <div className="results none">Nothing matches.</div>}
    </dialog>
  )
}

function Reminders({ due, onClose }: { due: string[]; onClose: () => void }) {
  const box = useRef<HTMLDivElement>(null), progress = useStore(s => s.progress), study = useStore(s => s.study)
  useEffect(() => {
    const out = (e: Event) => { if (!box.current?.parentElement?.contains(e.target as Node)) onClose() }, esc = (e: globalThis.KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    document.addEventListener('pointerdown', out); document.addEventListener('keydown', esc)
    return () => { document.removeEventListener('pointerdown', out); document.removeEventListener('keydown', esc) }
  }, [onClose])
  const next = TOPICS.find(t => topicProgress(progress[t.code], study[t.code]).status === 'new')
  return (
    <div className="popover" ref={box} role="dialog" aria-label="Reviews">
      <h2>{due.length ? `${due.length} review${due.length === 1 ? '' : 's'} due` : 'No reviews due'}</h2>
      {due.slice(0, 6).map(c => <Link key={c} to={`/learn/${c}#quiz`} onClick={onClose}><b>{c}</b> {TOPIC_BY_CODE[c]?.title}</Link>)}
      {!due.length && <p>Finish a quiz and the topic comes back here after 1, 3, 7, 21 and 60 days.</p>}
      {next && <Link className="pop-next" to={`/learn/${next.code}`} onClick={onClose}><b>Next new topic</b> {next.title}</Link>}
    </div>
  )
}

export function Ring({ value, size = 64, w = 4, children }: { value: number; size?: number; w?: number; children?: ReactNode }) {
  const r = (size - w) / 2, c = 2 * Math.PI * r, id = `rg${size}`
  return (
    <span className="ring" style={{ width: size, height: size }}>
      <svg width={size} height={size} aria-hidden="true"><defs><linearGradient id={id} x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#23dcff" /><stop offset="1" stopColor="#ff4fd0" /></linearGradient></defs>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="rgba(140,130,255,.22)" strokeWidth={w} />
        {value > 0 && <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={`url(#${id})`} strokeWidth={w} strokeLinecap="round" strokeDasharray={`${(c * Math.min(100, value)) / 100} ${c}`} transform={`rotate(-90 ${size / 2} ${size / 2})`} />}
      </svg>
      <span className="ring-in">{children}</span>
    </span>
  )
}

export default function Shell({ children }: { children: ReactNode }) {
  const [cmd, setCmd] = useState(false), [bell, setBell] = useState(false), [menu, setMenu] = useState(false)
  const { pathname } = useLocation(), progress = useStore(s => s.progress), study = useStore(s => s.study), activity = useStore(s => s.activity)
  const due = useMemo(() => dueCodes(study), [study]), done = doneCount(progress), days = streak(activity)
  const overall = useMemo(() => TOPICS.reduce((s, t) => s + topicProgress(progress[t.code], study[t.code]).percent, 0) / TOPICS.length, [progress, study])
  useEffect(() => { setMenu(false); setBell(false) }, [pathname])
  useEffect(() => {
    const h = (e: globalThis.KeyboardEvent) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setCmd(true) } if (e.key === 'Escape') setMenu(false) }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [])
  return (
    <div className="shell">
      <a className="skip" href="#main" onClick={e => { e.preventDefault(); document.getElementById('main')?.focus() }}>Skip to content</a>
      <aside className={`side${menu ? ' open' : ''}`} id="side">
        <Link to="/" className="brand" aria-label="ML Visualizer, home"><Logo /><span>ML<br />Visualizer</span></Link>
        <nav className="side-nav" aria-label="Main">
          {NAV.map(n => <NavLink key={n.to} to={n.to} end={n.to === '/'}><Icon name={n.icon} size={27} /><span>{n.label}</span></NavLink>)}
          <a href="landing.html"><Icon name="sparkle" size={27} /><span>About</span></a>
        </nav>
        <Waves />
      </aside>
      {menu && <button className="scrim" aria-label="Close menu" onClick={() => setMenu(false)} />}
      <div className="page">
        <header className="top">
          <button className="top-btn burger" aria-label="Open menu" aria-expanded={menu} aria-controls="side" onClick={() => setMenu(true)}><Icon name="menu" /></button>
          <span className="slashes" aria-hidden="true" />
          <SearchBox />
          <div className="top-tools">
            <button className="top-btn boxed" aria-label="Quick commands (Ctrl K)" title="Quick commands (Ctrl K)" onClick={() => setCmd(true)}><Icon name="terminal" size={26} /></button>
            <div className="bell"><button className="top-btn" aria-label={due.length ? `${due.length} reviews due` : 'Reviews'} title="Reviews" aria-expanded={bell} onClick={() => setBell(b => !b)}><Icon name="bell" size={34} w={1.5} />{due.length > 0 && <i className="dot" />}</button>{bell && <Reminders due={due} onClose={() => setBell(false)} />}</div>
            <Link to="/progress" className="orb" aria-label={`Progress tracker: ${done} of 85 mastered, ${days} day streak`} title="Progress tracker"><Ring value={overall} size={64} w={3}><span className="orb-in">{done > 0 || overall > 0 ? `${Math.round(overall)}%` : ''}</span></Ring></Link>
          </div>
        </header>
        <main id="main" tabIndex={-1}>{children}</main>
      </div>
      {cmd && <Commands onClose={() => setCmd(false)} />}
    </div>
  )
}
