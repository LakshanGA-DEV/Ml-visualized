import { useEffect } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { MODULE_HUES, MODULES, TOPICS } from '../content/topics'
import { dayKey, topicProgress, useStore, type Status } from '../store'
import { Icon } from '../ui/icons'
import { Ring } from '../ui/Shell'

const LABEL: Record<Status, string> = { new: 'Not started', learning: 'Learning', mastered: 'Mastered' }

export default function Learn() {
  const [sp, setSp] = useSearchParams(), show = sp.get('show') ?? 'all'
  const progress = useStore(s => s.progress), study = useStore(s => s.study), last = useStore(s => s.lastVisited)
  useEffect(() => { document.title = 'Learn | ML Visualizer' }, [])
  const st = Object.fromEntries(TOPICS.map(t => [t.code, topicProgress(progress[t.code], study[t.code])])), today = dayKey()
  const keep = (c: string) => show === 'all' || (show === 'due' ? !!study[c]?.due && study[c].due! <= today : st[c].status === show)
  const count = (v: string) => TOPICS.filter(t => v === 'due' ? study[t.code]?.due && study[t.code].due! <= today : st[t.code].status === v).length
  const next = TOPICS.find(t => st[t.code].status !== 'mastered')
  return (
    <>
      <div className="page-title with-side">
        <div><h1>Learn</h1><p>85 lessons in 8 modules. Each has the idea, a worked example, the maths, runnable Python with its real output, a live visualizer and a short quiz.</p></div>
        <div className="row-gap wrap">{last && <Link className="btn primary" to={`/learn/${last}`}>Continue {last}</Link>}{next && next.code !== last && <Link className="btn" to={`/learn/${next.code}`}>Next: {next.code}</Link>}</div>
      </div>
      <div className="chips" role="group" aria-label="Show">
        {([['all', 'All 85'], ['new', 'Not started'], ['learning', 'Learning'], ['mastered', 'Mastered'], ['due', 'Due for review']] as const).map(([v, l]) => <button key={v} className="chip" aria-pressed={show === v} onClick={() => setSp(v === 'all' ? {} : { show: v }, { replace: true })}>{l}{v !== 'all' && ` (${count(v)})`}</button>)}
      </div>
      {MODULES.map((m, i) => {
        const all = TOPICS.filter(t => t.module === m.id), ts = all.filter(t => keep(t.code))
        if (!ts.length) return null
        const pc = Math.round(all.reduce((s, t) => s + st[t.code].percent, 0) / all.length)
        return (
          <section key={m.id} className={`module h-${MODULE_HUES[i]}`}>
            <div className="mod-head"><Ring value={pc} size={52} w={5}><small>{pc}%</small></Ring><div><h2>{m.name}</h2><p>{m.blurb} <span className="muted">{m.range}, {all.filter(t => st[t.code].status === 'mastered').length} of {all.length} mastered</span></p></div><Link className="btn sm mod-tour" to={`/showcase/${m.id}`} aria-label={`Watch the ${m.name} tour`}><Icon name="start" size={15} />Watch the tour</Link></div>
            <div className="topics">
              {ts.map(t => (
                <Link key={t.code} to={`/learn/${t.code}`} className={`topic s-${st[t.code].status}`}>
                  <span className="t-code">{t.code}{last === t.code && <em>last opened</em>}</span><b>{t.title}</b>
                  <span className="t-foot"><i className="mini"><i style={{ width: `${st[t.code].percent}%` }} /></i>{st[t.code].status === 'mastered' ? <><Icon name="check" size={14} w={2.4} />Mastered</> : st[t.code].percent ? `${st[t.code].percent}%` : LABEL[st[t.code].status]}</span>
                </Link>
              ))}
            </div>
          </section>
        )
      })}
      {show !== 'all' && !TOPICS.some(t => keep(t.code)) && <p className="empty-note" role="status">{show === 'due' ? 'Nothing is due. Finish a quiz and it returns here on its review day.' : 'No topics here yet.'}</p>}
    </>
  )
}
