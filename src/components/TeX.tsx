// KaTeX is ~260 kB, so it loads only when a summary with maths is opened.
import 'katex/dist/katex.min.css'
import katex from 'katex'
import { useMemo } from 'react'

export default function TeX({ src }: { src: string }) {
  const html = useMemo(() => katex.renderToString(src, { displayMode: true, throwOnError: false }), [src])
  return <div className="math" dangerouslySetInnerHTML={{ __html: html }} />
}
