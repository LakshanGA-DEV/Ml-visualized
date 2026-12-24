// Index of the concept tours: one card per module, with a way to start its tour and to jump to any topic.
import { useEffect } from 'react'
import { Link } from 'react-router-dom'
import { TOUR_BY_CODE } from '../content/showcase'
import { MODULE_HUES, MODULES, TOPICS } from '../content/topics'
import { Icon } from '../ui/icons'

export default function Showcase() {
  useEffect(() => { document.title = 'Concept tours | ML Visualizer' }, [])
  return (
    <>
      <div className="page-title with-side">
        <div><h1>Concept tours</h1><p>All {TOPICS.length} topics as short animated panels. Every picture is a real run of the visualizer behind it. Start a module and watch it play, or jump straight to one topic.</p></div>
        <Link className="btn primary" to={`/showcase/${MODULES[0].id}`}><Icon name="start" size={17} />Start with {MODULES[0].name}</Link>
      </div>
      <div className="show-mods">
        {MODULES.map((m, i) => {
          const topics = TOPICS.filter(t => t.module === m.id)
          return (
            <section key={m.id} className={`show-mod h-${MODULE_HUES[i]}`} aria-labelledby={`mod-${m.id}`}>
              <header>
                <div><p className="t-code">{m.id} · {m.range}</p><h2 id={`mod-${m.id}`}>{m.name}</h2><p>{m.blurb}</p></div>
                <Link className="btn" to={`/showcase/${m.id}`} aria-label={`Start the ${m.name} tour`}><Icon name="start" size={16} />Start tour</Link>
              </header>
              <p className="show-count">{topics.length} topics</p>
              <ul>{topics.map(t => <li key={t.code}><Link to={`/showcase/${m.id}?topic=${t.code}`} title={TOUR_BY_CODE[t.code].caption}><code>{t.code}</code>{TOUR_BY_CODE[t.code].label}</Link></li>)}</ul>
            </section>
          )
        })}
      </div>
    </>
  )
}
