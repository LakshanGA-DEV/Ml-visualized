import { useEffect, useMemo, useState, type ChangeEvent } from 'react'
import { Link } from 'react-router-dom'
import { MODULES, TOPIC_BY_CODE, TOPICS } from '../content/topics'
import { saveFile } from '../run'
import { addDays, dayKey, decodeBackup, dueCodes, encodeBackup, quizPassed, streak, topicProgress, useStore } from '../store'
import { Icon } from '../ui/icons'
import { Ring } from '../ui/Shell'

const nice = (d: string) => new Date(`${d}T12:00:00`).toLocaleDateString(undefined, { day: 'numeric', month: 'short', weekday: 'short' })
export default function Progress() {
  const { progress, study, activity, notes, runs, restore, resetProgress } = useStore(), [msg, setMsg] = useState(''), [sure, setSure] = useState(false)
  useEffect(() => { document.title = 'Progress tracker | ML Visualizer' }, [])
  const st = useMemo(() => Object.fromEntries(TOPICS.map(t => [t.code, topicProgress(progress[t.code], study[t.code])])), [progress, study])
  const today = dayKey(), due = dueCodes(study), overall = Math.round(TOPICS.reduce((s, t) => s + st[t.code].percent, 0) / TOPICS.length), n = (v: string) => TOPICS.filter(t => st[t.code].status === v).length
  const next = TOPICS.find(t => st[t.code].status === 'learning') ?? TOPICS.find(t => st[t.code].status === 'new')
  const soon = Object.entries(study).filter(([, s]) => s.due && s.due > today).sort((a, b) => (a[1].due! < b[1].due! ? -1 : 1)).slice(0, 6)
  // 18 weeks, Monday first
  const end = addDays(today, 6 - ((new Date(`${today}T00:00`).getDay() + 6) % 7)), days = Array.from({ length: 126 }, (_, i) => addDays(end, i - 125))
  const weak = Object.entries(study).filter(([, s]) => s.of && !quizPassed(s)).map(([c]) => c)
  const load = async (e: ChangeEvent<HTMLInputElement>) => {
    const input = e.target, file = input.files?.[0]
    if (!file) return
    const b = decodeBackup(await file.text())
    if (b) restore(b)
    setMsg(b ? `Backup restored (topics: ${new Set([...Object.keys(b.progress), ...Object.keys(b.study)]).size}). Newer work was kept.` : 'That file is not a progress backup.')
    input.value = ''
  }
  return (
    <>
      <div className="page-title"><h1>Progress tracker</h1><p>A topic is mastered when you tick its four steps. Reading, watching and quiz results are recorded for you.</p></div>
      <div className="pr-top">
        <div className="card pr-ring"><Ring value={overall} size={150} w={11}><b>{overall}%</b><small>of all steps</small></Ring></div>
        <div className="stats">
          {([[n('mastered'), 'mastered', 'cyan'], [n('learning'), 'in progress', 'pink'], [Object.values(study).filter(quizPassed).length, 'quizzes passed', 'green'], [streak(activity), 'day streak', 'amber']] as const).map(([v, l, h]) => <div key={l} className={`card stat h-${h}`}><b>{v}</b><span>{l}</span></div>)}
          <div className="card next-up">{due.length ? <><span>Review first</span><b>{due[0]} {TOPIC_BY_CODE[due[0]]?.title}</b><Link className="btn primary" to={`/learn/${due[0]}#quiz`}>Take the quiz</Link></> : next ? <><span>{st[next.code].status === 'learning' ? 'Finish next' : 'Start next'}</span><b>{next.code} {next.title}</b><Link className="btn primary" to={`/learn/${next.code}`}>Open lesson</Link></> : <b>All 85 topics mastered.</b>}</div>
        </div>
      </div>
      <section className="card pad16"><h2>By module</h2>
        <div className="mods">{MODULES.map(m => { const ts = TOPICS.filter(t => t.module === m.id), pc = Math.round(ts.reduce((s, t) => s + st[t.code].percent, 0) / ts.length); return (
          <div key={m.id} className="mod-row"><span>{m.name}</span><div className="cells">{ts.map(t => <Link key={t.code} to={`/learn/${t.code}`} className={`cell-t s-${st[t.code].status}`} title={`${t.code} ${t.title}: ${st[t.code].percent}%`} aria-label={`${t.code} ${t.title}, ${st[t.code].percent}%`}>{t.code.slice(2)}</Link>)}</div><b>{pc}%</b></div>) })}</div>
        <p className="key"><i className="cell-t s-new" /> not started <i className="cell-t s-learning" /> learning <i className="cell-t s-mastered" /> mastered</p>
      </section>
      <div className="pr-two">
        <section className="card pad16"><h2>Study days</h2>
          <div className="heatdays" role="img" aria-label={`${Object.keys(activity).length} study days so far`}>{days.map(d => <i key={d} className={d > today ? 'future' : `a${Math.min(4, Math.ceil((activity[d] ?? 0) / 2))}`} title={`${nice(d)}: ${activity[d] ?? 0} steps`} />)}</div>
          <p className="muted">{Object.values(activity).reduce((a, b) => a + b, 0)} steps on {Object.keys(activity).length} {Object.keys(activity).length === 1 ? 'day' : 'days'}. The last 18 weeks are shown.</p></section>
        <section className="card pad16"><h2>Reviews</h2>
          {due.length > 0 && <ul className="rev">{due.slice(0, 8).map(c => <li key={c}><Link to={`/learn/${c}#quiz`}><b>{c}</b> {TOPIC_BY_CODE[c]?.title}</Link><span className="tag hot">due</span></li>)}</ul>}
          {soon.length > 0 && <ul className="rev">{soon.map(([c, s]) => <li key={c}><Link to={`/learn/${c}#quiz`}><b>{c}</b> {TOPIC_BY_CODE[c]?.title}</Link><span className="tag">{nice(s.due!)}</span></li>)}</ul>}
          {!due.length && !soon.length && <p className="muted">Finish a quiz and the topic comes back after 1, 3, 7, 21 and 60 days, so you remember it.</p>}
          {weak.length > 0 && <p>Quizzes to retry: {weak.map((c, i) => <span key={c}>{i > 0 && ', '}<Link to={`/learn/${c}#quiz`}>{c}</Link></span>)}</p>}</section>
      </div>
      <section className="card pad16 backup"><h2>Backup</h2><p className="muted">Progress lives in this browser only. Save a file to move it to another one or to keep it safe.</p>
        <div className="row-gap wrap"><button className="btn" onClick={() => saveFile('ml-visualizer-progress.json', encodeBackup({ progress, study, activity, notes, runs }), 'application/json')}><Icon name="download" size={17} />Save a backup</button><label className="btn">Restore a backup<input className="sr-only" type="file" accept="application/json,.json" onChange={load} /></label>
          {sure ? <><button className="btn danger" onClick={() => { resetProgress(); setSure(false); setMsg('Progress cleared. Notes and experiments were kept.') }}>Yes, clear my progress</button><button className="btn" onClick={() => setSure(false)}>Keep it</button></> : <button className="btn ghost" onClick={() => setSure(true)}>Reset progress</button>}
          <span role="status" className="status">{msg}</span></div></section>
    </>
  )
}
