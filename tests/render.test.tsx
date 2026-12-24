// Server-side render checks: every page, every visualizer and every picture type renders without throwing.
import { renderToString } from 'react-dom/server'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import Markdown from '../src/components/Markdown'
import Quiz from '../src/components/Quiz'
import { loadLesson } from '../src/content/lessons'
import { TOPICS } from '../src/content/topics'
import { ALGOS, runAlgo } from '../src/engine/registry'
import Algorithms from '../src/pages/Algorithms'
import Datasets from '../src/pages/Datasets'
import Experiments from '../src/pages/Experiments'
import Home from '../src/pages/Home'
import Learn from '../src/pages/Learn'
import Lesson from '../src/pages/Lesson'
import ModuleTour from '../src/pages/ModuleTour'
import Notebook from '../src/pages/Notebook'
import Progress from '../src/pages/Progress'
import Showcase from '../src/pages/Showcase'
import Visualizer from '../src/pages/Visualizer'
import Shell from '../src/ui/Shell'
import { PanelView } from '../src/viz/Panels'

const at = (url: string) => renderToString(
  <MemoryRouter initialEntries={[url]}>
    <Shell>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/algorithms" element={<Algorithms />} />
        <Route path="/visualizer/:id?" element={<Visualizer />} />
        <Route path="/datasets" element={<Datasets />} />
        <Route path="/experiments" element={<Experiments />} />
        <Route path="/learn" element={<Learn />} />
        <Route path="/learn/:code" element={<Lesson />} />
        <Route path="/notebook" element={<Notebook />} />
        <Route path="/progress" element={<Progress />} />
        <Route path="/showcase" element={<Showcase />} />
        <Route path="/showcase/:moduleId" element={<ModuleTour />} />
      </Routes>
    </Shell>
  </MemoryRouter>,
)
const count = (html: string, re: RegExp) => new Set(html.match(re)).size

describe('pages', () => {
  it('home shows the menu, the concepts and the three doors', () => {
    const html = at('/')
    for (const t of ['Start Visualizing', 'Explore Algorithms', 'Explore ML Concepts', 'Interactive', 'Run Experiments', 'Notebook']) expect(html).toContain(t)
  })
  it('algorithms lists every visualizer once', () => expect(count(at('/algorithms'), /href="\/visualizer\/\w+"/g)).toBeGreaterThanOrEqual(ALGOS.length))
  it('learn and progress list all 85 topics', () => {
    expect(count(at('/learn'), /href="\/learn\/M\d{3}"/g)).toBe(85)
    expect(count(at('/progress'), /href="\/learn\/M\d{3}"/g)).toBe(85)
  })
  it('datasets, experiments and notebook render', () => {
    expect(at('/datasets')).toContain('Iris flowers')
    expect(at('/experiments')).toContain('Compare models fairly')
    expect(at('/notebook')).toContain('All 85 as one notebook')
  })
  it('the concept tours render and are linked from home, learn, algorithms and every lesson', () => {
    expect(count(at('/showcase'), /href="\/showcase\/M0\d\?topic=M\d{3}"/g)).toBe(85)
    expect(at('/showcase/M04')).toContain('Tour controls')
    for (const url of ['/', '/algorithms']) expect(at(url)).toContain('href="/showcase"')
    expect(count(at('/learn'), /href="\/showcase\/M0\d"/g)).toBe(8)
    expect(at('/learn/M059')).toContain('href="/showcase/M06?topic=M059"')
  })
  it('unknown addresses show a way back', () => {
    expect(at('/learn/M999')).toContain('See all lessons')
    expect(at('/visualizer/nope')).toContain('See all algorithms')
    expect(at('/showcase/nope')).toContain('See all concept tours')
  })
  it.each(TOPICS.map(t => t.code))('lesson page %s', code => expect(at(`/learn/${code}`)).toContain('Tick these to master it'))
})

describe('lesson content', () => {
  it.each(TOPICS.map(t => t.code))('%s renders without broken formulas', async code => {
    const l = await loadLesson(code)
    const html = renderToString(<MemoryRouter>{l.sections.map(s => <Markdown key={s.id} src={s.body} />)}<Quiz code={code} quiz={l.quiz} /></MemoryRouter>)
    expect(html).not.toContain('katex-error')
    expect(html).not.toMatch(/\*\*|\$\$/)
  })
})

describe('visualizers', () => {
  it.each(ALGOS.map(a => a.id))('%s: page, data and complexity', id => {
    expect(at(`/visualizer/${id}`)).toContain('Preparing the first run')
    expect(at(`/visualizer/${id}?tab=data`).length).toBeGreaterThan(3000)
    expect(at(`/visualizer/${id}?tab=cost`)).toContain('Space')
  })
  it.each(ALGOS.map(a => a.id))('%s: every picture can be drawn', id => {
    const frames = runAlgo(id, undefined, {}).frames, pick = [0, 0.3, 0.6, 1].map(f => frames[Math.round(f * (frames.length - 1))])
    for (const f of pick) for (const p of f.panels) {
      const html = renderToString(<PanelView p={p} slot="half" />)
      expect(html).toContain('panel')
      expect(html, `${id}: ${p.title}`).not.toMatch(p.kind === 'table' ? /undefined|Infinity/ : /NaN|undefined|Infinity/) // a table may show NaN for a missing cell
    }
  })
})
