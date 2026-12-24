import { useState, type ReactNode } from 'react'

const TOKEN = /(#.*$)|("""[\s\S]*?"""|f?r?"(?:[^"\\\n]|\\.)*"|f?r?'(?:[^'\\\n]|\\.)*')|\b(def|for|in|if|else|elif|while|return|break|continue|and|or|not|import|from|as|assert|lambda|with|True|False|None|class|pass|yield|is)\b|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b/gm
export function highlight(src: string): ReactNode[] {
  const out: ReactNode[] = []
  let last = 0, k = 0
  for (const m of src.matchAll(TOKEN)) {
    if (m.index > last) out.push(src.slice(last, m.index))
    out.push(<span key={k++} className={m[1] ? 'cm' : m[2] ? 'st' : m[3] ? 'kw' : 'nu'}>{m[0]}</span>)
    last = m.index + m[0].length
  }
  out.push(src.slice(last))
  return out
}

/** A script with the output it really produced. */
export default function CodeBlock({ code, output, name }: { code: string; output: string; name: string }) {
  const [msg, setMsg] = useState('Copy')
  const copy = async () => { try { await navigator.clipboard.writeText(code); setMsg('Copied') } catch { setMsg('Copy failed') } setTimeout(() => setMsg('Copy'), 1800) }
  return (
    <div className="codeblock">
      <div className="cb-head"><span>{name}.py</span><button className="btn ghost sm" onClick={copy}>{msg}</button></div>
      <pre tabIndex={0}><code>{highlight(code)}</code></pre>
      {output && <><div className="cb-head out">Output</div><pre className="cb-out" tabIndex={0}>{output}</pre></>}
    </div>
  )
}
