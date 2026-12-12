import { describe, expect, it } from 'vitest'
import { MODULES, TOPICS } from '../src/content/topics'
import { ALGOS, algosForTopic } from '../src/engine/registry'

describe('topic content', () => {
  it('has exactly 85 topics M001..M085 in order', () => {
    expect(TOPICS).toHaveLength(85)
    TOPICS.forEach((t, i) => expect(t.code).toBe(`M${String(i + 1).padStart(3, '0')}`))
  })
  it('every topic belongs to a module and has a complete summary', () => {
    const ids = new Set(MODULES.map(m => m.id))
    for (const t of TOPICS) {
      expect(ids.has(t.module)).toBe(true)
      for (const k of ['intuition', 'why', 'example', 'pitfall', 'practice', 'syntax'] as const) expect(t[k].length).toBeGreaterThan(10)
      expect(t.how.length).toBeGreaterThan(0)
    }
  })
  it('every algorithm points at real topic codes', () => {
    const codes = new Set(TOPICS.map(t => t.code))
    for (const a of ALGOS) for (const c of a.topics) expect(codes.has(c), `${a.id} → ${c}`).toBe(true)
  })
  it('every topic has at least one visualiser', () => {
    const missing = TOPICS.filter(t => algosForTopic(t.code).length === 0).map(t => t.code)
    expect(missing).toEqual([])
  })
})
