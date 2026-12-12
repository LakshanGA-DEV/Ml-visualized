import { describe, expect, it } from 'vitest'
import { detectTask, parseBaskets, parsePoints, parseRatings, parseTable, parseValues } from '../src/components/parse'

describe('user data parsers', () => {
  it('reads labelled points with a header', () => {
    const r = parsePoints('x,y,label\n1,2,0\n2,3,1\n3,1,0\n4,4,1', true)
    expect(r.ok && r.data.length).toBe(4)
  })
  it('explains a bad line in plain words', () => {
    const r = parsePoints('1,2\n3\n4,5\n6,7', false)
    expect(r.ok).toBe(false)
    if (!r.ok) expect(r.error).toMatch(/Line 2/)
  })
  it('treats empty cells as missing in tables', () => {
    const r = parseTable('a,b\n1,\n2,3\n,4')
    expect(r.ok && r.data.rows[0][1]).toBe(null)
  })
  it('rejects ratings outside 1-5', () => {
    expect(parseRatings('1,2\n3,9').ok).toBe(false)
  })
  it('dedupes basket items and limits counts', () => {
    const r = parseBaskets('a,a,b\nb,c\na,c\na,b,c')
    expect(r.ok && r.data[0]).toEqual(['a', 'b'])
    expect(parseValues('1 2 3').ok).toBe(false)
  })
  it('detects the task from the shape of the data', () => {
    expect('kind' in detectTask('1,2,0\n2,3,1\n3,4,0\n5,5,1') && (detectTask('1,2,0\n2,3,1\n3,4,0\n5,5,1') as { kind: string }).kind).toBe('labeled')
    expect((detectTask('1,2.5\n2,3.1\n3,4\n5,5.2') as { kind: string }).kind).toBe('points')
    expect((detectTask('1\n2\n3\n4\n5\n6\n7\n8') as { kind: string }).kind).toBe('values')
  })
})
