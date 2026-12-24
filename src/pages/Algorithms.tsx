import { useEffect } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { ALGO_INFO, FAMILIES } from '../content/families'
import { ALGOS, IN_ORDER } from '../engine/registry'
import { Icon } from '../ui/icons'

export default function Algorithms() {
  const [sp, setSp] = useSearchParams(), family = sp.get('family') ?? '', q = sp.get('q') ?? ''
  useEffect(() => { document.title = 'Algorithms | ML Visualizer' }, [])
  const set = (k: string, v: string) => { const n = new URLSearchParams(sp); if (v) n.set(k, v); else n.delete(k); setSp(n, { replace: true }) }
  const words = q.toLowerCase().split(/\s+/).filter(Boolean)
  const list = IN_ORDER.filter(a => (!family || ALGO_INFO[a.id].family === family) && words.every(w => `${a.name} ${a.topics.join(' ')} ${ALGO_INFO[a.id].blurb} ${ALGO_INFO[a.id].family}`.toLowerCase().includes(w)))
  return (
    <>
      <div className="page-title with-side"><div><h1>Algorithms</h1><p>{ALGOS.length} step-by-step visualizers. Pick one, press play, then change its settings or feed it your own data.</p></div><Link className="btn" to="/showcase"><Icon name="start" size={16} />Watch the concept tours</Link></div>
      <div className="filters">
        <div className="chips" role="group" aria-label="Family">
          <button className="chip" aria-pressed={!family} onClick={() => set('family', '')}>All</button>
          {FAMILIES.map(f => <button key={f.name} className={`chip h-${f.hue}`} aria-pressed={family === f.name} onClick={() => set('family', family === f.name ? '' : f.name)}>{f.name}</button>)}
        </div>
        <input className="input" type="search" placeholder="Filter by name or topic code" aria-label="Filter algorithms" value={q} onChange={e => set('q', e.target.value)} />
      </div>
      {FAMILIES.filter(f => list.some(a => ALGO_INFO[a.id].family === f.name)).map(f => (
        <section key={f.name} className="fam">
          <h2 className={`h-${f.hue}`}>{f.name} <small>{f.blurb}</small></h2>
          <div className="cards">
            {list.filter(a => ALGO_INFO[a.id].family === f.name).map(a => (
              <Link key={a.id} to={`/visualizer/${a.id}`} className={`tile h-${f.hue}`}><b>{a.name}</b><span>{ALGO_INFO[a.id].blurb}</span><small>{a.topics.slice(0, 4).join('  ')}</small></Link>
            ))}
          </div>
        </section>
      ))}
      {!list.length && <p className="empty-note" role="status">Nothing matches. Clear the filter to see everything.</p>}
    </>
  )
}
