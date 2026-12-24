// A deliberately small Markdown reader: paragraphs, lists, tables, callouts, `code`, **bold**, $maths$ and $$maths$$.
import 'katex/dist/katex.min.css'
import katex from 'katex'
import { Fragment, memo, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { TOPIC_BY_CODE } from '../content/topics'

const tex = (src: string, displayMode: boolean) => katex.renderToString(src, { displayMode, throwOnError: false, strict: false })

export function Inline({ text }: { text: string }) {
  const out: ReactNode[] = []
  let last = 0, k = 0
  for (const m of text.matchAll(/`([^`]+)`|\*\*([^*]+)\*\*|\$([^$]+)\$|\b(M0\d\d)\b/g)) {
    if (m.index > last) out.push(text.slice(last, m.index))
    if (m[1] !== undefined) out.push(<code key={k++}>{m[1]}</code>)
    else if (m[2] !== undefined) out.push(<strong key={k++}><Inline text={m[2]} /></strong>)
    else if (m[4] !== undefined) out.push(TOPIC_BY_CODE[m[4]] ? <Link key={k++} to={`/learn/${m[4]}`} title={TOPIC_BY_CODE[m[4]].title}>{m[4]}</Link> : m[4])
    else out.push(<span key={k++} dangerouslySetInnerHTML={{ __html: tex(m[3], false) }} />)
    last = m.index + m[0].length
  }
  out.push(text.slice(last))
  return <>{out.map((n, i) => <Fragment key={i}>{n}</Fragment>)}</>
}
const cells = (l: string) => l.replace(/^\||\|$/g, '').split('|').map(c => c.trim())

function Markdown({ src }: { src: string }) {
  return <>{src.split(/\n{2,}/).map((block, i) => {
    const lines = block.trim().split('\n'), first = lines[0]
    if (!first) return null
    if (first.startsWith('$$')) return <div key={i} className="math" tabIndex={0} dangerouslySetInnerHTML={{ __html: tex(block.trim().replace(/^\$\$|\$\$$/g, ''), true) }} />
    if (first.startsWith('|')) return (
      <div key={i} className="tbl-wrap lesson-table" tabIndex={0}><table className="tbl">
        <thead><tr>{cells(first).map((c, j) => (c ? <th key={j}><Inline text={c} /></th> : <th key={j}><span className="sr-only">Row</span></th>))}</tr></thead>
        <tbody>{lines.slice(2).map((l, r) => <tr key={r}>{cells(l).map((c, j) => <td key={j}><Inline text={c} /></td>)}</tr>)}</tbody>
      </table></div>
    )
    if (/^\d+\. /.test(first)) return <ol key={i}>{lines.map((l, j) => <li key={j}><Inline text={l.replace(/^\d+\. /, '')} /></li>)}</ol>
    if (first.startsWith('- ')) return <ul key={i}>{lines.map((l, j) => <li key={j}><Inline text={l.slice(2)} /></li>)}</ul>
    if (first.startsWith('> ')) return <p key={i} className="callout"><Inline text={lines.map(l => l.replace(/^> ?/, '')).join(' ')} /></p>
    return <p key={i}><Inline text={lines.join(' ')} /></p>
  })}</>
}
export default memo(Markdown)
