import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useLocation, useParams } from 'react-router-dom'
import CodeBlock from '../components/CodeBlock'
import Markdown from '../components/Markdown'
import Quiz from '../components/Quiz'
import { loadLesson, type Lesson as L } from '../content/lessons'
import { MODULES, TOPICS, TOPIC_BY_CODE, type Topic } from '../content/topics'
import { algosForTopic } from '../engine/registry'
import type { Algo } from '../engine/types'
import { notebookOf } from '../notebook'
import { saveFile, useRun } from '../run'
import { CHECKS, quizPassed, topicProgress, useStore } from '../store'
import { Icon } from '../ui/icons'
import { Ring } from '../ui/Shell'
import Stage, { useStage } from '../viz/Stage'

export default function Lesson() {
  const { code = '' } = useParams(), topic = TOPIC_BY_CODE[code.toUpperCase()]
  if (!topic) return <div className="page-title"><h1>No lesson called {code}</h1><p><Link className="btn" to="/learn">See all lessons</Link></p></div>
  return <Page key={topic.code} topic={topic} />
}

function Page({ topic }: { topic: Topic }) {
  const [lesson, setLesson] = useState<L | null>(null), [err, setErr] = useState(false)
  const { hash } = useLocation(), visit = useStore(s => s.visit), markRead = useStore(s => s.markRead), end = useRef<HTMLDivElement>(null)
  const algos = useMemo(() => algosForTopic(topic.code), [topic]), [pick, setPick] = useState(0)
  const idx = TOPICS.indexOf(topic), prev = TOPICS[idx - 1], next = TOPICS[idx + 1], mod = MODULES.find(m => m.id === topic.module)
  useEffect(() => { visit(topic.code); document.title = `${topic.code} ${topic.title} | ML Visualizer`; loadLesson(topic.code).then(setLesson, () => setErr(true)) }, [topic, visit])
  useEffect(() => { if (lesson && hash) document.getElementById(hash.slice(1))?.scrollIntoView() }, [lesson, hash])
  // The lesson counts as read once its last section has been on screen for two seconds, and not within the first 20 seconds.
  useEffect(() => {
    if (!lesson || !end.current || typeof IntersectionObserver === 'undefined') return
    const opened = Date.now()
    let t = 0
    const io = new IntersectionObserver(([e]) => { clearTimeout(t); if (e.isIntersecting) t = window.setTimeout(() => markRead(topic.code), Math.max(2000, 20000 - (Date.now() - opened))) })
    io.observe(end.current)
    return () => { io.disconnect(); clearTimeout(t) }
  }, [lesson, topic, markRead])

  const secs = lesson?.sections ?? [], cut = secs.findIndex(s => s.id === 'how-it-works') + 1, math = secs.findIndex(s => s.id === 'the-maths') + 1
  const block = (list: typeof secs) => list.map(s => <section key={s.id} id={s.id} className="l-sec"><h2>{s.title}</h2><Markdown src={s.body} /></section>)
  const toc = [...secs.slice(0, cut), { id: 'see-it', title: 'See it move' }, ...secs.slice(cut, math), { id: 'python', title: 'Python' }, ...secs.slice(math), { id: 'quiz', title: 'Quiz' }]
  return (
    <div className="lesson">
      <article>
        <header className="l-head">
          <p className="crumbs"><Link to="/learn">Learn</Link> <span>/</span> {mod?.name}</p>
          <h1><span className="l-code">{topic.code}</span> {topic.title}</h1>
          <p className="l-lead">{topic.intuition}</p>
          <Link className="btn sm l-tour" to={`/showcase/${topic.module}?topic=${topic.code}`}><Icon name="start" size={15} />Watch the concept tour</Link>
          <p className="muted">{lesson ? `About ${lesson.minutes} minutes to read, plus the visualizer and quiz` : 'Loading…'}</p>
        </header>
        {err && <p className="status err" role="alert">The lesson text could not be loaded. Check your connection and reload the page.</p>}
        {!lesson && !err && <div className="loading-bar" role="status" aria-label="Loading" />}
        {lesson && (
          <>
            {block(secs.slice(0, cut))}
            <section id="see-it" className="l-sec">
              <h2>See it move</h2>
              {algos.length > 1 && <div className="chips" role="group" aria-label="Visualizer">{algos.map((a, i) => <button key={a.id} className="chip" aria-pressed={i === pick} onClick={() => setPick(i)}>{a.name}</button>)}</div>}
              <Embedded key={algos[pick].id} algo={algos[pick]} code={topic.code} />
            </section>
            {block(secs.slice(cut, math))}
            <section id="python" className="l-sec">
              <h2>Python</h2>
              <p className="l-syntax">In short: <code>{topic.syntax}</code></p>
              <CodeBlock code={lesson.python} output={lesson.output} name={topic.code} />
              <button className="btn sm" onClick={() => saveFile(`${topic.code}.ipynb`, notebookOf([{ code: topic.code, title: topic.title, python: lesson.python }]), 'application/x-ipynb+json')}><Icon name="download" size={16} />Download as a Jupyter notebook</button>
            </section>
            {block(secs.slice(math))}
            <section id="quiz" className="l-sec"><h2>Quiz</h2><Quiz code={topic.code} quiz={lesson.quiz} /></section>
            <div ref={end} />
            <nav className="l-next" aria-label="Lessons">{prev ? <Link className="btn" to={`/learn/${prev.code}`}>← {prev.code} {prev.title}</Link> : <span />}{next && <Link className="btn primary" to={`/learn/${next.code}`}>{next.code} {next.title} →</Link>}</nav>
          </>
        )}
      </article>
      <aside className="l-side" aria-label="Your progress and notes">
        <Tracker code={topic.code} />
        <Notes code={topic.code} />
        <nav className="card toc" aria-label="On this page"><h2>On this page</h2>{toc.map(s => <a key={s.id} href={`#${s.id}`} onClick={e => { e.preventDefault(); document.getElementById(s.id)?.scrollIntoView({ behavior: window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' }) }}>{s.title}</a>)}</nav>
      </aside>
    </div>
  )
}

function Embedded({ algo, code }: { algo: Algo; code: string }) {
  const run = useRun(algo), st = useStage(algo, run, false, code)
  return <Stage run={run} st={st} keys={false}><div className="stage-foot"><Link className="btn sm" to={`/visualizer/${algo.id}`}><Icon name="play" size={16} />Open in the Visualizer to change settings and data</Link></div></Stage>
}

function Tracker({ code }: { code: string }) {
  const checks = useStore(s => s.progress[code]) ?? [false, false, false, false], study = useStore(s => s.study[code]), toggle = useStore(s => s.toggleCheck)
  const p = topicProgress(checks, study), auto: [string, boolean, string][] = [['Read the lesson', p.auto[0], 'read'], ['Watched to the last step', p.auto[1], 'watched'], [study?.of ? `Quiz: best ${study.best} of ${study.of}` : 'Passed the quiz', quizPassed(study), 'quiz']]
  return (
    <div className="card tracker">
      <div className="tr-head"><Ring value={p.percent} size={58} w={5}><small>{p.percent}%</small></Ring><div><h2>{p.status === 'mastered' ? 'Mastered' : p.status === 'learning' ? 'Learning' : 'Not started'}</h2><small className="muted">{study?.due ? `Review on ${study.due}` : 'Your progress on this topic'}</small></div></div>
      <ul className="auto">{auto.map(([l, on, k]) => <li key={k} className={on ? 'on' : ''}><span className="box"><Icon name="check" size={13} w={3} /></span>{l}<span className="sr-only">{on ? ' (done)' : ' (not yet)'}</span></li>)}</ul>
      <fieldset><legend>Tick these to master it</legend>{CHECKS.map((c, i) => <label key={i}><input type="checkbox" checked={checks[i]} onChange={() => toggle(code, i)} /> {c}</label>)}</fieldset>
    </div>
  )
}
export function Notes({ code, rows = 5 }: { code: string; rows?: number }) {
  const note = useStore(s => s.notes[code]) ?? '', set = useStore(s => s.setNote)
  return <div className="card notes"><label htmlFor={`note-${code}`}>My notes on {code}</label><textarea id={`note-${code}`} rows={rows} value={note} placeholder="Explain it in your own words…" onChange={e => set(code, e.target.value)} /><small className="muted">Saved in this browser as you type.</small></div>
}
