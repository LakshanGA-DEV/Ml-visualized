// Server-side render smoke tests: every page and every topic renders without throwing.
import { renderToString } from 'react-dom/server'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import { TOPICS } from '../src/content/topics'
import Board from '../src/pages/Board'
import Lab from '../src/pages/Lab'
import TopicPage from '../src/pages/TopicPage'
import { ALGOS } from '../src/engine/registry'

const at = (url: string) => renderToString(
  <MemoryRouter initialEntries={[url]}>
    <Routes>
      <Route path="/" element={<Board />} />
      <Route path="/lab" element={<Lab />} />
      <Route path="/t/:code" element={<TopicPage />} />
    </Routes>
  </MemoryRouter>,
)

describe('pages render', () => {
  it('board shows all 85 squares', () => {
    const html = at('/')
    expect((html.match(/href="\/t\/M\d{3}"/g) ?? []).length).toBe(85)
  })
  it('lab renders with suggestions for the sample data', () => {
    expect(at('/lab')).toContain('Predict y from x')
  })
  it('unknown topic shows a way back', () => {
    expect(at('/t/M999')).toContain('Back to the board')
  })
  for (const t of TOPICS) {
    it(`summary ${t.code}`, () => {
      const html = at(`/t/${t.code}?tab=summary`)
      expect(html).toContain(t.title.replace(/&/g, '&amp;').split(' ')[0])
      expect(html).toContain('Finish this square')
    })
  }
  for (const a of ALGOS) {
    it(`visualize + data tabs for ${a.id}`, () => {
      expect(at(`/t/${a.topics[0]}?algo=${a.id}`)).toContain('Preparing the first run')
      expect(at(`/t/${a.topics[0]}?algo=${a.id}&tab=data`)).toMatch(/Run on my data|Solve this world|builds its own example/)
      expect(at(`/t/${a.topics[0]}?algo=${a.id}&tab=complexity`)).toContain('Time')
    })
  }
})
