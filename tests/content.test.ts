// Every topic must have a complete lesson, a working quiz, a script with saved output and a visualizer.
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import katex from 'katex'
import { describe, expect, it } from 'vitest'
import { DATASETS, readTable, tableDataset, toPoints } from '../src/content/datasets'
import { ALGO_INFO, FAMILIES } from '../src/content/families'
import { HEADINGS, loadLesson } from '../src/content/lessons'
import outputs from '../src/content/outputs.json'
import { MODULES, TOPICS } from '../src/content/topics'
import { ALGOS, algosForTopic } from '../src/engine/registry'
import { notebookOf } from '../src/notebook'

const lessons = Object.fromEntries(await Promise.all(TOPICS.map(async t => [t.code, await loadLesson(t.code)] as const)))
const cells = (l: string) => l.replace(/^\||\|$/g, '').split('|').length

describe('topics', () => {
  it('has exactly 85 topics M001..M085 in order, each in a module', () => {
    expect(TOPICS).toHaveLength(85)
    const ids = new Set(MODULES.map(m => m.id))
    TOPICS.forEach((t, i) => {
      expect(t.code).toBe(`M${String(i + 1).padStart(3, '0')}`)
      expect(ids.has(t.module)).toBe(true)
      for (const k of ['title', 'syntax', 'intuition'] as const) expect(t[k].length, `${t.code} ${k}`).toBeGreaterThan(3)
    })
  })
  it('every topic has at least one visualizer and every visualizer real topics', () => {
    expect(TOPICS.filter(t => !algosForTopic(t.code).length).map(t => t.code)).toEqual([])
    const codes = new Set(TOPICS.map(t => t.code))
    // two visualizers with the same claim to a topic: the registry must name the first one
    for (const t of TOPICS) { const [a, b] = algosForTopic(t.code), at = (x?: typeof a) => x?.topics.indexOf(t.code) ?? -1; if (b && at(a) === at(b)) expect(readFileSync('src/engine/registry.ts', 'utf8'), t.code).toContain(`${t.code}: '${a.id}'`) }
    for (const a of ALGOS) for (const c of a.topics) expect(codes.has(c), `${a.id} → ${c}`).toBe(true)
  })
  it('every visualizer has a family and a description, and nothing extra is described', () => {
    expect(Object.keys(ALGO_INFO).sort()).toEqual(ALGOS.map(a => a.id).sort())
    for (const f of FAMILIES) expect(Object.values(ALGO_INFO).some(i => i.family === f.name), f.name).toBe(true)
  })
  it('there are no lesson files without a topic', () => {
    expect(readdirSync('src/content/lessons').sort()).toEqual(TOPICS.map(t => `${t.code}.md`))
    expect(readdirSync('src/content/python').filter(f => f.endsWith('.py')).sort()).toEqual(TOPICS.map(t => `${t.code}.py`))
    expect(Object.keys(outputs).sort()).toEqual(TOPICS.map(t => t.code))
  })
})

describe.each(TOPICS.map(t => [t.code, t.title]))('lesson %s %s', code => {
  const l = lessons[code]
  it('has every section, in order, with real content', () => {
    expect(l.sections.map(s => s.title)).toEqual([...HEADINGS])
    for (const s of l.sections) expect(s.body.length, s.title).toBeGreaterThan(60)
  })
  it('has three questions with one right answer each and an explanation', () => {
    expect(l.quiz).toHaveLength(3)
    for (const q of l.quiz) {
      expect(q.options, q.q).toHaveLength(3)
      expect(q.options.filter(o => o.right), q.q).toHaveLength(1)
      expect(new Set(q.options.map(o => o.text)).size).toBe(3)
      expect(q.why.length, q.q).toBeGreaterThan(8)
    }
  })
  it('has valid formulas and even tables', () => {
    const all = [...l.sections.map(s => s.body), ...l.quiz.flatMap(q => [q.q, q.why, ...q.options.map(o => o.text)])]
    for (const body of all) {
      const noCode = body.replace(/`[^`]*`/g, '')
      for (const m of noCode.matchAll(/\$\$([\s\S]+?)\$\$|\$([^$]+)\$/g)) expect(() => katex.renderToString(m[1] ?? m[2], { throwOnError: true, strict: false }), m[0]).not.toThrow()
      expect((noCode.match(/\$/g) ?? []).length % 2, body.slice(0, 60)).toBe(0)
    }
    for (const s of l.sections) for (const block of s.body.split(/\n{2,}/)) if (block.startsWith('|')) {
      const rows = block.split('\n')
      expect(rows[1]).toMatch(/^[|\-: ]+$/)
      for (const r of rows) expect(cells(r), r).toBe(cells(rows[0]))
    }
  })
  it('has a script with its saved output', () => {
    expect(l.python).toContain('print(')
    expect(l.python).not.toContain('# --- checks')
    expect(l.output.length).toBeGreaterThan(20)
    expect(l.output).not.toMatch(/Traceback|Warning/)
  })
})

describe('quiz answers', () => {
  it('are not always in the same place', () => {
    const at = [0, 0, 0]
    for (const l of Object.values(lessons)) for (const q of l.quiz) at[q.options.findIndex(o => o.right)]++
    for (const n of at) expect(n).toBeGreaterThan(50)
  })
})

describe('datasets', () => {
  it.each(DATASETS)('$name has the size it announces and clean numbers', async card => {
    const d = await card.load(), [rows, cols] = card.size.match(/\d+/g)!.map(Number)
    expect([d.X.length, d.y.length, d.columns.length]).toEqual([rows, rows, cols])
    expect(d.X.every(r => r.length === cols && r.every(Number.isFinite)) && d.y.every(Number.isFinite)).toBe(true)
    if (d.classes) expect(new Set(d.y)).toEqual(new Set(d.classes.map((_, i) => i)))
    const pts = toPoints(d, 0, Math.min(1, cols - 1))
    expect(pts.length).toBe(Math.min(300, rows))
  })
  it('reads a pasted table, drops text columns and incomplete rows, and picks the task', () => {
    const csv = 'name;hours;pass\n' + Array.from({ length: 14 }, (_, i) => `P${i};${i === 3 ? '' : i};${i > 6 ? 'yes' : 'no'}`).join('\n')
    const t = readTable(csv, 'marks')
    if (!t.ok) throw new Error(t.error)
    const r = tableDataset(t.table)
    if ('error' in r) throw new Error(r.error)
    expect(r.data).toMatchObject({ task: 'classify', columns: ['hours'], classes: ['no', 'yes'] })
    expect(r.data.X).toHaveLength(13)
    expect(r.notes).toHaveLength(2)
  })
  it('explains what is wrong with a bad table', () => {
    const body = (row: string) => Array.from({ length: 12 }, () => row).join('\n')
    for (const [csv, say] of [['', 'at least 10 rows'], [`a\n${body('1')}`, 'at least two columns'], [`1,2\n${body('1,2')}`, 'column names'], [`a,a\n${body('1,2')}`, 'same name'], [`a,b\n${body('1,2')}\n1,2,3`, 'Row 14 has 3 cells']]) {
      const r = readTable(csv, 't')
      expect(!r.ok && r.error).toContain(say)
    }
  })
})

describe('notebooks', () => {
  it('are valid nbformat 4 files that contain the whole script', () => {
    const nb = JSON.parse(notebookOf([{ code: 'M025', title: 'Linear regression', python: lessons.M025.python, note: 'mine' }]))
    expect(nb.nbformat).toBe(4)
    expect(nb.cells.map((c: { cell_type: string }) => c.cell_type)).toEqual(['markdown', 'code'])
    expect(nb.cells[1].source.join('')).toBe(lessons.M025.python)
    expect(new Set(nb.cells.map((c: { id: string }) => c.id)).size).toBe(2)
  })
})

describe('repository', () => {
  it('has the files the README links to', () => {
    const md = readFileSync('README.md', 'utf8')
    for (const m of md.matchAll(/\]\((?!https?:|#)([^)]+)\)/g)) expect(existsSync(m[1].split('#')[0]), m[1]).toBe(true)
  })
})
