// Three questions with instant feedback. The best score is saved and decides when the topic comes back for review.
import { useState } from 'react'
import type { Question } from '../content/lessons'
import { dayKey, REVIEW_GAPS, useStore } from '../store'
import { Inline } from './Markdown'

export default function Quiz({ code, quiz }: { code: string; quiz: Question[] }) {
  const [picked, setPicked] = useState<number[]>(() => quiz.map(() => -1))
  const [round, setRound] = useState(0)
  const finish = useStore(s => s.finishQuiz), study = useStore(s => s.study[code])
  const answered = picked.filter(p => p >= 0).length, score = picked.filter((p, i) => p >= 0 && quiz[i].options[p].right).length, done = answered === quiz.length
  const choose = (i: number, j: number) => {
    if (picked[i] >= 0) return
    const next = picked.map((p, k) => (k === i ? j : p))
    setPicked(next)
    if (next.every(p => p >= 0)) finish(code, next.filter((p, k) => quiz[k].options[p].right).length, quiz.length)
  }
  return (
    <div className="quiz" key={round}>
      {quiz.map((q, i) => {
        const p = picked[i]
        return (
          <fieldset key={i} className="card quiz-q">
            <legend><span className="q-no">{i + 1}</span> <Inline text={q.q} /></legend>
            {q.options.map((o, j) => {
              const state = p < 0 ? '' : o.right ? ' right' : j === p ? ' wrong' : ' off'
              return <button key={j} className={`q-opt${state}`} disabled={p >= 0} aria-pressed={j === p} onClick={() => choose(i, j)}><span className="q-mark" aria-hidden="true">{p < 0 ? String.fromCharCode(65 + j) : o.right ? '✓' : j === p ? '✕' : String.fromCharCode(65 + j)}</span><span><Inline text={o.text} /></span></button>
            })}
            <div role="status">{p >= 0 && <p className={`q-why ${q.options[p].right ? 'ok' : 'no'}`}><b>{q.options[p].right ? 'Right. ' : 'Not quite. '}</b><Inline text={q.why} /></p>}</div>
          </fieldset>
        )
      })}
      {done && (
        <div className="card quiz-end" role="status">
          <b>{score} of {quiz.length} right</b>
          <span>{score / quiz.length >= 2 / 3 ? 'Passed. ' : 'Read the explanations and try again. '}{study?.due && (study.due <= dayKey() ? 'Review is due today.' : `Next review on ${study.due}${study.box !== undefined ? ` (level ${study.box + 1} of ${REVIEW_GAPS.length})` : ''}.`)}</span>
          <button className="btn" onClick={() => { setPicked(quiz.map(() => -1)); setRound(r => r + 1) }}>Try again</button>
        </div>
      )}
    </div>
  )
}
