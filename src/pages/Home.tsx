import { useEffect, useMemo } from 'react'
import { Link } from 'react-router-dom'
import { TOPIC_BY_CODE, TOPICS } from '../content/topics'
import { doneCount, dueCodes, streak, topicProgress, useStore } from '../store'
import HeroScene from '../ui/HeroScene'
import { ConceptArt, Icon } from '../ui/icons'
import TourLink from '../ui/TourLink'

const fam = (f: string) => `/algorithms?family=${encodeURIComponent(f)}`
const CONCEPTS = [
  { title: 'Regression', art: 'regression', hue: 'cyan', to: fam('Regression') }, { title: 'Classification', art: 'classification', hue: 'pink', to: fam('Classification') },
  { title: 'Clustering', art: 'clustering', hue: 'green', to: fam('Clustering') }, { title: 'Dimensionality Reduction', art: 'dimension', hue: 'amber', to: fam('Dimensionality reduction') },
  { title: 'Neural Networks', art: 'neural', hue: 'violet', to: '/visualizer/mlp' }, { title: 'Decision Trees', art: 'trees', hue: 'red', to: fam('Trees and ensembles') },
]
const DOORS = [
  { title: 'Interactive Playground', text: 'Tune parameters and see results in real time.', icon: 'pad', hue: 'teal', to: '/visualizer' },
  { title: 'Learn & Visualize', text: 'Concepts + visual intuition + practice.', icon: 'book', hue: 'purple', to: '/learn' },
  { title: 'Run Experiments', text: 'Try on real datasets and analyze results.', icon: 'flask', hue: 'gold', to: '/experiments' },
]

export default function Home() {
  const progress = useStore(s => s.progress), study = useStore(s => s.study), activity = useStore(s => s.activity), last = useStore(s => s.lastVisited)
  useEffect(() => { document.title = 'ML Visualizer' }, [])
  const s = useMemo(() => { const all = TOPICS.map(t => topicProgress(progress[t.code], study[t.code])); return { learning: all.filter(a => a.status === 'learning').length, percent: Math.round(all.reduce((a, b) => a + b.percent, 0) / all.length), next: TOPICS[all.findIndex(a => a.status !== 'mastered')] ?? TOPICS[0], due: dueCodes(study).length } }, [progress, study])
  const cont = last && TOPIC_BY_CODE[last] && topicProgress(progress[last], study[last]).status !== 'mastered' ? TOPIC_BY_CODE[last] : s.next
  return (
    <div className="home">
      <section className="hero">
        <div className="hero-text">
          <p className="eyebrow">Interactive <i>•</i> Intuitive <i>•</i> Hands-on</p>
          <h1><span className="t1">ML</span> <span className="t2">Visualizer</span></h1>
          <p className="tagline">See, Play, and Understand Machine Learning</p>
          <div className="cta">
            <Link to="/visualizer" className="neon-btn pink"><svg width="26" height="26" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 3v18l15-9z" fill="currentColor" /></svg>Start Visualizing</Link>
            <Link to="/algorithms" className="neon-btn cyan"><Icon name="sparkle" size={30} />Explore Algorithms</Link>
          </div>
        </div>
        <HeroScene />
        <Link to="/datasets" className="insight" aria-label="From data to insight: open the datasets">
          <svg width="40" height="40" viewBox="0 0 40 40" aria-hidden="true"><rect x="1" y="22" width="9" height="16" rx="2" fill="#a14bff" /><rect x="15" y="13" width="9" height="25" rx="2" fill="#6f6bff" /><rect x="29" y="1" width="9" height="37" rx="2" fill="#2f9bff" /></svg>
          <span>From<br />Data to<br /><b>Insight</b></span>
          <svg className="insight-wave" viewBox="0 0 200 90" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="iw" x1="0" x2="1"><stop offset="0" stopColor="#1fd8d8" /><stop offset=".6" stopColor="#7a6bff" /><stop offset="1" stopColor="#d13cff" /></linearGradient><linearGradient id="iwf" x1="0" x2="1"><stop offset="0" stopColor="#12b5b5" stopOpacity=".5" /><stop offset="1" stopColor="#7a1dff" stopOpacity=".75" /></linearGradient></defs><path d="M36 90C62 66 84 50 112 58s56 18 66-14 14-40 22-42v88z" fill="url(#iwf)" /><path d="M36 90C62 66 84 50 112 58s56 18 66-14 14-40 22-42" fill="none" stroke="url(#iw)" strokeWidth="4" vectorEffect="non-scaling-stroke" /></svg>
        </Link>
      </section>

      <section aria-labelledby="concepts">
        <div className="sec-head"><span className="sec-ic"><Icon name="layers" size={36} w={1.5} /></span><h2 id="concepts">Explore ML Concepts</h2><Link to="/algorithms" className="view-all">View All <Icon name="arrow" size={19} w={2} /></Link></div>
        <div className="concepts">{CONCEPTS.map(c => <Link key={c.title} to={c.to} className={`concept h-${c.hue}`}><ConceptArt kind={c.art} /><span className={c.title.includes(' ') ? 'two' : ''}>{c.title}</span></Link>)}</div>
      </section>

      <section className="doors" aria-label="Ways to study">
        {DOORS.map(d => <Link key={d.title} to={d.to} className={`door h-${d.hue}`}><Icon name={d.icon} size={54} w={1.5} /><span><b>{d.title}</b><small>{d.text}</small></span><i className="go"><Icon name="arrow" size={18} w={2} /></i></Link>)}
      </section>

      <TourLink />

      <section className="home-progress" aria-label="Your progress">
        <div className="hp-bar"><b>{doneCount(progress)} of 85 topics mastered</b><span className="bar" role="img" aria-label={`${s.percent}% of all steps done`}><i style={{ width: `${s.percent}%` }} /></span><span className="muted">{s.learning} in progress{s.due ? `, ${s.due} review${s.due === 1 ? '' : 's'} due` : ''}{streak(activity) > 1 ? `, ${streak(activity)} days in a row` : ''}</span></div>
        <Link to={`/learn/${cont.code}`} className="btn primary">{last ? 'Continue' : 'Start'}: {cont.code} {cont.title}</Link>
        <Link to="/progress" className="btn">Progress tracker</Link>
      </section>
    </div>
  )
}
