// Reads the lesson files. Each lesson is a small Markdown file plus a Python script whose real output is saved in outputs.json.
import outputs from './outputs.json'

export interface Section { id: string; title: string; body: string }
export interface Question { q: string; options: { text: string; right: boolean }[]; why: string }
export interface Lesson { code: string; minutes: number; sections: Section[]; quiz: Question[]; python: string; output: string }

/** The headings every lesson has, in this order. The Python script and the quiz are added by the page. */
export const HEADINGS = ['Intuition', 'Why it exists', 'How it works', 'Worked example', 'The maths', 'The code, explained', 'When to use it', 'Common mistakes', 'Practice', 'Remember'] as const
export const slug = (s: string) => s.toLowerCase().replace(/[^a-z]+/g, '-').replace(/^-|-$/g, '')

const texts = import.meta.glob<string>('./lessons/*.md', { query: '?raw', import: 'default' })
const scripts = import.meta.glob<string>('./python/*.py', { query: '?raw', import: 'default' })
const CHECKS_MARK = '# --- checks'
/** Lines after the marker only test the numbers quoted in the lesson, so learners do not see them. */
export const visibleScript = (py: string) => py.split(CHECKS_MARK)[0].trimEnd()

export function parseLesson(code: string, md: string, py: string): Lesson {
  const parts = md.replace(/\r/g, '').split(/^## /m).slice(1).map(p => { const k = p.indexOf('\n'); return { title: p.slice(0, k).trim(), body: p.slice(k + 1).trim() } })
  const quizText = parts.find(p => p.title === 'Quiz')?.body ?? ''
  const quiz = quizText.split(/^\? /m).slice(1).map(b => {
    const lines = b.trim().split('\n').map(l => l.trim()).filter(Boolean)
    return { q: lines[0], options: lines.filter(l => /^[-*] /.test(l)).map(l => ({ text: l.slice(2), right: l[0] === '*' })), why: lines.filter(l => l.startsWith('> ')).map(l => l.slice(2)).join(' ') }
  })
  const sections = parts.filter(p => p.title !== 'Quiz').map(p => ({ id: slug(p.title), ...p }))
  const words = sections.reduce((s, p) => s + p.body.split(/\s+/).length, 0)
  return { code, sections, quiz, python: visibleScript(py), output: (outputs as Record<string, string>)[code] ?? '', minutes: Math.max(4, Math.round(words / 130)) }
}
export async function loadLesson(code: string): Promise<Lesson> {
  const [md, py] = await Promise.all([texts[`./lessons/${code}.md`](), scripts[`./python/${code}.py`]()])
  return parseLesson(code, md, py)
}
export const loadScript = async (code: string) => visibleScript(await scripts[`./python/${code}.py`]())
export const outputOf = (code: string) => (outputs as Record<string, string>)[code] ?? ''
