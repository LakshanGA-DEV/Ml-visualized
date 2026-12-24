import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import CodeBlock from '../components/CodeBlock'
import { loadScript, outputOf } from '../content/lessons'
import { MODULES, TOPIC_BY_CODE, TOPICS } from '../content/topics'
import { notebookOf } from '../notebook'
import { saveFile } from '../run'
import { useStore } from '../store'
import { Icon } from '../ui/icons'
import { Notes } from './Lesson'

export default function Notebook() {
  const [sp, setSp] = useSearchParams(), last = useStore(s => s.lastVisited), notes = useStore(s => s.notes), [q, setQ] = useState(''), [src, setSrc] = useState(''), [busy, setBusy] = useState(false)
  const asked = (sp.get('topic') ?? '').toUpperCase(), code = TOPIC_BY_CODE[asked] ? asked : last && TOPIC_BY_CODE[last] ? last : 'M001', topic = TOPIC_BY_CODE[code]
  useEffect(() => { document.title = 'Notebook | ML Visualizer' }, [])
  useEffect(() => { let on = true; loadScript(code).then(s => { if (on) setSrc(s) }, () => { if (on) setSrc('# The script could not be loaded. Reload the page to try again.') }); return () => { on = false } }, [code])
  const all = async () => { setBusy(true); try { const scripts = await Promise.all(TOPICS.map(t => loadScript(t.code))); saveFile('ml-visualizer-85-topics.ipynb', notebookOf(TOPICS.map((t, i) => ({ code: t.code, title: t.title, python: scripts[i], note: notes[t.code] }))), 'application/x-ipynb+json') } finally { setBusy(false) } }
  const words = q.toLowerCase().split(/\s+/).filter(Boolean), hit = TOPICS.filter(t => words.every(w => `${t.code} ${t.title} ${t.syntax} ${notes[t.code] ?? ''}`.toLowerCase().includes(w)))
  return (
    <>
      <div className="page-title with-side"><div><h1>Notebook</h1><p>Every lesson's Python script with its real output, next to your own notes. Download a notebook and run it in Jupyter, VS Code or Google Colab.</p></div>
        <div className="row-gap wrap"><button className="btn" onClick={all} disabled={busy}><Icon name="download" size={17} />{busy ? 'Building…' : 'All 85 as one notebook'}</button><button className="btn" disabled={!Object.keys(notes).length} onClick={() => saveFile('my-ml-notes.md', TOPICS.filter(t => notes[t.code]).map(t => `## ${t.code} ${t.title}\n\n${notes[t.code]}\n`).join('\n'), 'text/markdown')}><Icon name="download" size={17} />My notes</button></div></div>
      <div className="nb">
        <div className="card nb-list">
          <input className="input" type="search" placeholder="Find a topic, function or note" aria-label="Find a topic, function or note" value={q} onChange={e => setQ(e.target.value)} />
          <div className="nb-scroll" tabIndex={-1}>{MODULES.map(m => { const ts = hit.filter(t => t.module === m.id); return ts.length ? <div key={m.id}><h2>{m.name}</h2>{ts.map(t => <button key={t.code} aria-pressed={t.code === code} onClick={() => setSp({ topic: t.code }, { replace: true })}><span>{t.code}</span>{t.title}{notes[t.code] && <i title="Has notes" aria-label="has notes" />}</button>)}</div> : null })}{!hit.length && <p className="empty-note">Nothing matches.</p>}</div>
        </div>
        <div className="nb-main">
          <div className="nb-head"><h2><span className="l-code">{code}</span> {topic.title}</h2><Link className="btn sm" to={`/learn/${code}`}><Icon name="book" size={16} />Lesson</Link><button className="btn sm" onClick={() => saveFile(`${code}.ipynb`, notebookOf([{ code, title: topic.title, python: src, note: notes[code] }]), 'application/x-ipynb+json')}><Icon name="download" size={16} />.ipynb</button></div>
          <CodeBlock code={src} output={outputOf(code)} name={code} />
          <Notes key={code} code={code} rows={9} />
        </div>
      </div>
    </>
  )
}
