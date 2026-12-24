// The concept tours: honest content for all 85 topics, sampling, cache, clock, worker queue and pages.
import { readFileSync } from 'node:fs'
import { renderToString } from 'react-dom/server'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { SHOWCASE, TOUR_BY_CODE } from '../src/content/showcase'
import { MODULES, TOPICS } from '../src/content/topics'
import { ALGO_BY_ID, algosForTopic, runAlgo, sanitizeParams } from '../src/engine/registry'
import type { Frame, Trace } from '../src/engine/types'
import ModuleTour, { stopsOf, TourView, wide, type Slot } from '../src/pages/ModuleTour'
import Showcase from '../src/pages/Showcase'
import { dataFor, FILL, planFor, resultOf, sampleSteps, SEED, SegmentCache, spread, toSegment, type Segment } from '../src/showcase/segments'
import { thumbRows } from '../src/viz/Panels'
import { FAILED, HOLD, stepTime, Tour, type TourState } from '../src/showcase/tour'

const traceOf = (code: string) => { const p = planFor(code); return runAlgo(p.algo.id, dataFor(p), p.params, true, SEED) }
const CODES = TOPICS.map(t => t.code)
const RUNS = Object.fromEntries(CODES.map(c => { const trace = traceOf(c); return [c, { trace, seg: toSegment(planFor(c), trace) }] }))
const text = (html: string) => html.replace(/<!-- -->/g, '').replace(/&#x27;/g, "'").replace(/&quot;/g, '"').replace(/&amp;/g, '&').replace(/&gt;/g, '>').replace(/&lt;/g, '<')

describe('content', () => {
  it('has exactly one entry per topic, in the order of the curriculum', () => {
    expect(SHOWCASE.map(t => t.code)).toEqual(CODES)
    expect(MODULES.map(m => TOPICS.filter(t => t.module === m.id).length)).toEqual([12, 12, 12, 12, 8, 9, 10, 10])
    expect(MODULES.reduce((n, m) => n + stopsOf(m.id).length, 0)).toBe(85)
  })
  it.each(CODES)('%s says something real and points at something that exists', code => {
    const t = TOUR_BY_CODE[code], p = planFor(code), changed = t.algo ?? t.preset ?? t.params ?? t.steps
    expect(t.label.length).toBeGreaterThan(2); expect(t.label.length).toBeLessThanOrEqual(30)
    expect(t.caption).toMatch(/^[A-Z].*[.?]$/); expect(t.caption.length).toBeLessThanOrEqual(62)
    expect(t.note).toMatch(/^[A-Z0-9].*\.$/); expect(t.note.length).toBeGreaterThan(50); expect(t.note.length).toBeLessThanOrEqual(200)
    expect(`${t.label} ${t.caption} ${t.note}`).not.toMatch(/todo|tbd|lorem|placeholder|xxx|coming soon/i)
    expect(algosForTopic(code)).toContain(p.algo)
    expect(p.algo.presets.map(q => q.id)).toContain(p.preset)
    expect(sanitizeParams(p.algo, p.params, dataFor(p)), 'settings the visualizer accepts as they are').toEqual(p.params)
    for (const k of Object.keys(t.params ?? {})) expect(p.algo.params.map(q => q.key)).toContain(k)
    if (changed) expect(t.why?.length, 'every change needs a reason').toBeGreaterThan(40)
    else expect(t.why).toBeUndefined()
  })
  it('repeats no label, caption or note, and no two topics play the same run', () => {
    for (const key of ['label', 'caption', 'note'] as const) expect(new Set(SHOWCASE.map(t => t[key])).size, key).toBe(85)
    expect(new Set(CODES.map(c => { const p = planFor(c); return JSON.stringify([p.algo.id, p.preset, p.params, p.tour.steps]) })).size).toBe(85)
  })
  it('uses the primary visualizer unless a reason is given', () => {
    for (const c of CODES) if (!TOUR_BY_CODE[c].algo) expect(planFor(c).algo).toBe(algosForTopic(c)[0])
  })
})

describe('runs', () => {
  it.each(CODES)('%s keeps its first and last step, every change of line and every new result', code => {
    const { trace, seg } = RUNS[code], { tour } = planFor(code)
    const chosen = tour.steps ? tour.steps.flatMap(([a, b]) => trace.frames.map((_, i) => i).slice(a, b)) : trace.frames.map((_, i) => i)
    expect(seg.steps[0]).toBe(chosen[0]); expect(seg.steps.at(-1)).toBe(chosen.at(-1))
    chosen.forEach((i, k) => { if (k && (trace.frames[i].line !== trace.frames[chosen[k - 1]].line || resultOf(trace.frames[i], trace) !== resultOf(trace.frames[chosen[k - 1]], trace))) expect(seg.steps).toContain(i) })
    expect(seg.frames.length).toBeGreaterThanOrEqual(Math.min(FILL, chosen.length))
    // every number, note and code line is the one the engine produced
    seg.frames.forEach((f, k) => { expect(f.note).toBe(trace.frames[seg.steps[k]].note); expect(f.line).toBe(trace.frames[seg.steps[k]].line) })
    expect(seg.code).toEqual(trace.code); expect(seg.headline).toBe(trace.headline)
    expect(seg.frames.at(-1)!.panels.length, 'a final picture').toBeGreaterThan(0)
    expect(seg.frames.every(f => f.panels.length <= 2)).toBe(true)
  })
  it('is the same for every visitor', () => { for (const c of ['M010', 'M044', 'M075']) expect(JSON.stringify({ ...traceOf(c), ms: 0 })).toBe(JSON.stringify({ ...RUNS[c].trace, ms: 0 })) })
  it('samples evenly between the steps that must stay', () => {
    expect(spread(5, 24)).toEqual([0, 1, 2, 3, 4]); expect(spread(83, 24)).toHaveLength(24); expect(spread(83, 24).at(-1)).toBe(82)
    const f = (line: number, v?: number): Frame => ({ line, note: '', panels: [], vars: v === undefined ? undefined : { Score: v } })
    const long = Array.from({ length: 100 }, (_, i) => f(i === 41 ? 2 : 1, i < 77 ? 0 : 1))
    const kept = sampleSteps(long, { metrics: { score: 1 } })
    for (const i of [0, 41, 42, 77, 99]) expect(kept).toContain(i)
    expect(kept.length).toBeLessThanOrEqual(FILL + 3)
  })
  it('the coverage table in docs/ is up to date', async () => { await expect(coverage()).toMatchFileSnapshot('../docs/showcase-coverage.md') })
})

/** docs/showcase-coverage.md, written from topics.ts, registry.ts and showcase.ts. */
function coverage() {
  const status = (c: string) => { const t = TOUR_BY_CODE[c]; return t.built ? 'built' : t.why ? 'framed' : 'ready' }, count = (cs: string[], s: string) => cs.filter(c => status(c) === s).length
  const mods = MODULES.map(m => ({ m, cs: TOPICS.filter(t => t.module === m.id).map(t => t.code) })), sum = (s: string) => `${mods.map(x => count(x.cs, s)).join(' + ')} = ${count(CODES, s)}`
  const out = ['# Concept tours: coverage of all 85 topics', '', 'Generated from `topics.ts`, `registry.ts` and `showcase.ts` by `tests/showcase.test.tsx`, which fails when this file is out of date. To refresh it: `npx vitest run tests/showcase.test.tsx -u`.', '',
    '- **ready**: the default run of the primary visualizer teaches the topic as it is.', '- **framed**: another example, other settings, other steps or another visualizer of the topic. The reason is given below.', '- **built**: a visualizer was written or extended for this topic.', '',
    '| Module | Topics | Ready | Framed | Built |', '|---|---|---|---|---|', ...mods.map(({ m, cs }) => `| ${m.id} ${m.name} | ${cs.length} | ${count(cs, 'ready')} | ${count(cs, 'framed')} | ${count(cs, 'built')} |`),
    `| **All** | **${CODES.length}** | **${count(CODES, 'ready')}** | **${count(CODES, 'framed')}** | **${count(CODES, 'built')}** |`, '', `Topics: ${mods.map(x => x.cs.length).join(' + ')} = ${CODES.length}. Ready: ${sum('ready')}. Framed: ${sum('framed')}. Built: ${sum('built')}. Together ${count(CODES, 'ready')} + ${count(CODES, 'framed')} + ${count(CODES, 'built')} = ${CODES.length}.`, '',
    'Steps are given as played / recorded. Every run uses seed 7.', '']
  for (const { m, cs } of mods) {
    out.push(`## ${m.id} ${m.name}`, '', '| Topic | Visualizer | Also | Example | Settings changed | Steps | Pictures | Status |', '|---|---|---|---|---|---|---|---|')
    for (const c of cs) {
      const p = planFor(c), { seg, trace } = RUNS[c]
      out.push(`| ${c} ${TOPICS.find(t => t.code === c)!.title} | \`${p.algo.id}\` | ${p.others.map(a => `\`${a.id}\``).join(', ') || '-'} | ${p.preset} | ${Object.entries(p.tour.params ?? {}).map(([k, v]) => `${k} = ${v}`).join(', ') || '-'} | ${seg.steps.length} / ${trace.frames.length} | ${[...new Set(seg.frames.flatMap(f => f.panels.map(q => q.kind)))].join(', ')} | ${status(c)} |`)
    }
    const notes = cs.filter(c => status(c) !== 'ready').flatMap(c => { const t = TOUR_BY_CODE[c]; return [`- **${c}**: ${[t.built, t.why].filter(Boolean).join(' ')}`] })
    out.push('', ...notes, ...(notes.length ? [''] : []))
  }
  return `${out.join('\n').trimEnd()}\n`
}

describe('cache', () => {
  const seg = (code: string) => ({ headline: code }) as Segment
  it('holds a fixed number of runs and drops the one unused for longest', async () => {
    const run = vi.fn(async (c: string) => seg(c)), c = new SegmentCache(run, 3)
    for (const k of ['a', 'b', 'c']) await c.load(k)
    await c.load('a') // used again, so b is now the oldest
    await c.load('d')
    expect(c.size).toBe(3); expect(c.peek('b')).toBeUndefined(); expect(c.peek('a')?.headline).toBe('a')
    expect(run).toHaveBeenCalledTimes(4)
    expect(new SegmentCache(run).bound).toBeGreaterThanOrEqual(2 * 12) // two of the largest modules
  })
  it('computes a run once for two callers, and again after a failure', async () => {
    const run = vi.fn(async (c: string) => seg(c)), c = new SegmentCache(run)
    await Promise.all([c.load('a'), c.load('a')]); expect(run).toHaveBeenCalledTimes(1)
    run.mockRejectedValueOnce(new Error('no')); await expect(c.load('b')).rejects.toThrow('no'); expect((await c.load('b')).headline).toBe('b')
  })
  it('does not hand an abandoned run to the next caller', async () => {
    const c = new SegmentCache((k, signal) => new Promise((ok, no) => { if (signal) signal.addEventListener('abort', () => no(new Error('left'))); else ok(seg(k)) })), stop = new AbortController()
    const first = c.load('a', stop.signal); stop.abort()
    expect((await c.load('a')).headline).toBe('a'); await expect(first).rejects.toThrow('left')
  })
})

describe('thumbnails', () => {
  it('a table keeps the highlighted rows and says how many are left out', () => {
    const p = { kind: 'table' as const, columns: ['a', 'b'], rows: Array.from({ length: 12 }, (_, i) => [i, i]), hiCells: [[9, 1]] as [number, number][] }, t = thumbRows(p)
    expect(t.rest).toBe(6); expect(t.p.rows.map(r => r[0])).toEqual([6, 7, 8, 9, 10, 11]); expect(t.p.rows[t.p.hiCells![0][0]][0]).toBe(9)
    expect(thumbRows({ ...p, rows: p.rows.slice(0, 7) }).rest).toBe(0)
    expect(thumbRows({ ...p, columns: [...'abcdefghi'], rows: [[...'abcdefghi']] }).p.columns).toEqual(['a', 'b', 'c', 'd', 'e', '…'])
  })
})

describe('worker queue', () => {
  const posted: { algoId: string; reqId: number }[] = []
  let answer: (ok?: boolean) => Promise<void>
  beforeEach(() => {
    posted.length = 0
    vi.stubGlobal('window', globalThis)
    vi.stubGlobal('Worker', class { onmessage?: (e: unknown) => void; terminate() {}; postMessage(m: { algoId: string; reqId: number }) { posted.push(m); answer = async (ok = true) => { this.onmessage?.({ data: ok ? { type: 'trace', reqId: m.reqId, trace: { algoId: m.algoId } } : { type: 'error', reqId: m.reqId, message: 'broken' } }); await new Promise(r => setTimeout(r)) } } })
  })
  afterEach(() => vi.unstubAllGlobals())
  const client = async () => new (await import('../src/worker/client')).EngineClient()
  const order = () => posted.map(m => m.algoId)

  it('answers every queued job, one at a time and in order', async () => {
    const c = await client(), jobs = ['a', 'b', 'c'].map(k => c.enqueue(k, null, {}))
    expect(order()).toEqual(['a'])
    for (let i = 0; i < 3; i++) await answer()
    expect((await Promise.all(jobs)).map(t => t.algoId)).toEqual(['a', 'b', 'c']); expect(order()).toEqual(['a', 'b', 'c'])
  })
  it('keeps "latest wins" for the visualizer, which also goes first', async () => {
    const c = await client(), { Superseded } = await import('../src/worker/client')
    const q1 = c.enqueue('q1', null, {}), q2 = c.enqueue('q2', null, {}), v1 = c.run('v1', null, {}), lost = expect(v1).rejects.toBeInstanceOf(Superseded), v2 = c.run('v2', null, {})
    await lost
    await answer(); await answer(); await answer()
    expect(order()).toEqual(['q1', 'v2', 'q2']) // the older run was replaced, no queued job was
    expect((await v2).algoId).toBe('v2'); await expect(Promise.all([q1, q2])).resolves.toHaveLength(2)
  })
  it('goes on after a failed job, and a job can leave the line', async () => {
    const c = await client(), stop = new AbortController(), a = c.enqueue('a', null, {}), b = c.enqueue('b', null, {}, 7, stop.signal), d = c.enqueue('d', null, {}), fails = expect(a).rejects.toThrow('broken'), left = expect(b).rejects.toThrow('superseded')
    stop.abort(); await answer(false); await answer()
    await fails; await left; expect((await d).algoId).toBe('d'); expect(order()).toEqual(['a', 'd'])
  })
})

describe('tour', () => {
  const doc = { hidden: false, listeners: new Set<() => void>(), addEventListener(_: string, f: () => void) { this.listeners.add(f) }, removeEventListener(_: string, f: () => void) { this.listeners.delete(f) } }
  beforeEach(() => { vi.useFakeTimers(); doc.hidden = false; doc.listeners.clear(); vi.stubGlobal('document', doc) })
  afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals() })
  const start = (steps: number[], calm = false, at = 0) => { const t = new Tour(steps.length, calm, at); steps.forEach((n, i) => t.setSteps(i, n)); t.start(); return t }

  it('plays the topics in order and stops at the end of the module', () => {
    const t = start([2, 3, 1]), seen: string[] = []
    t.subscribe(() => { const k = `${t.get().at}.${t.get().frame}`; if (seen.at(-1) !== k) seen.push(k) })
    vi.advanceTimersByTime(60000)
    expect(seen).toEqual(['0.1', '1.0', '1.1', '1.2', '2.0']); expect(t.get()).toMatchObject({ playing: false, ended: true, done: [true, true, true] })
    expect(vi.getTimerCount()).toBe(0) // no loop
    t.toggle(); expect(t.get()).toMatchObject({ at: 0, frame: 0, playing: true, ended: false })
  })
  it('visits all topics of every module in curriculum order', () => {
    for (const m of MODULES) {
      const stops = stopsOf(m.id), t = start(stops.map(s => RUNS[s.topic.code].seg.frames.length)), seen = [stops[0].topic.code]
      t.subscribe(() => { const c = stops[t.get().at].topic.code; if (c !== seen.at(-1)) seen.push(c) })
      vi.advanceTimersByTime(600000); t.stop()
      expect(seen).toEqual(TOPICS.filter(x => x.module === m.id).map(x => x.code)); expect(t.get().ended).toBe(true)
    }
  })
  it('does not start by itself with reduced motion, shows the final step and can be stepped', () => {
    const t = start([5, 4], true)
    vi.advanceTimersByTime(60000)
    expect(t.get()).toMatchObject({ playing: false, at: 0, frame: 4, resting: true })
    t.step(-1); expect(t.get()).toMatchObject({ frame: 3, playing: false }); t.next(); expect(t.get()).toMatchObject({ at: 1, frame: 3, playing: false })
    t.play(); expect(t.get()).toMatchObject({ at: 1, frame: 0, playing: true })
  })
  it('waits for a run that is still loading and moves past one that failed', () => {
    const t = new Tour(3); t.start(); vi.advanceTimersByTime(60000); expect(t.get().at).toBe(0)
    t.setSteps(0, FAILED); vi.advanceTimersByTime(HOLD.failed); expect(t.get().at).toBe(1); expect(t.get().done[0]).toBe(false)
    t.setSteps(1, 1); t.setSteps(2, 1); vi.advanceTimersByTime(60000); expect(t.get().ended).toBe(true)
  })
  it('pauses while the tab is hidden and leaves nothing behind', () => {
    const t = start([9, 9]); vi.advanceTimersByTime(HOLD.first); const { frame } = t.get(); expect(frame).toBe(1)
    doc.hidden = true; doc.listeners.forEach(f => f()); expect(vi.getTimerCount()).toBe(0); vi.advanceTimersByTime(60000); expect(t.get().frame).toBe(1)
    doc.hidden = false; doc.listeners.forEach(f => f()); vi.advanceTimersByTime(HOLD.step); expect(t.get().frame).toBe(2)
    t.stop(); expect(vi.getTimerCount()).toBe(0); expect(doc.listeners.size).toBe(0)
  })
  it('jumps, restarts and changes speed', () => {
    const t = start([4, 4, 4], false, 2); expect(t.get().at).toBe(2)
    t.previous(); expect(t.get()).toMatchObject({ at: 1, frame: 0, playing: true }); t.go(99); expect(t.get().at).toBe(2)
    t.pause(); t.pick(1); expect(t.get()).toMatchObject({ at: 1, frame: 0, playing: true })
    const calm = start([4, 4], true); calm.pick(1); expect(calm.get()).toMatchObject({ at: 1, frame: 3, playing: false }); calm.stop()
    t.restart(); expect(t.get()).toMatchObject({ at: 0, frame: 0 }); t.setSpeed(2); vi.advanceTimersByTime(HOLD.first / 2); expect(t.get().frame).toBe(1)
  })
  it('keeps long runs to about 15 seconds without racing', () => {
    expect(stepTime(4)).toBe(HOLD.step); expect(stepTime(32)).toBe(500); expect(stepTime(500)).toBe(HOLD.quick)
  })
})

const at = (url: string) => text(renderToString(<MemoryRouter initialEntries={[url]}><Routes><Route path="/showcase" element={<Showcase />} /><Route path="/showcase/:moduleId" element={<ModuleTour />} /></Routes></MemoryRouter>))
const panels = (html: string) => [...html.matchAll(/id="panel-(M\d{3})"/g)].map(m => m[1])
const act = { toggle() {}, previous() {}, next() {}, restart() {}, pick() {}, step() {}, setSpeed() {} }
const state = (s: Partial<TourState> = {}): TourState => ({ at: 0, frame: 0, playing: true, ended: false, resting: false, done: [], speed: 1, ...s })
const view = (id: string, slots: (code: string) => Slot, s: Partial<TourState> = {}) => { const stops = stopsOf(id); return text(renderToString(<MemoryRouter><TourView mod={MODULES.find(m => m.id === id)!} stops={stops} slots={stops.map(x => slots(x.topic.code))} s={state(s)} height={190} act={act} /></MemoryRouter>)) }

describe('pages', () => {
  it('the index starts every module and links every topic', () => {
    const html = at('/showcase')
    for (const m of MODULES) { expect(html).toContain(`href="/showcase/${m.id}"`); expect(html).toContain(m.blurb); expect(html).toContain(m.range) }
    for (const t of TOPICS) expect(html).toContain(`href="/showcase/${t.module}?topic=${t.code}"`)
  })
  it.each(MODULES.map(m => m.id))('%s shows its panels in order, each with label, caption and links', id => {
    const html = at(`/showcase/${id}`), topics = TOPICS.filter(t => t.module === id)
    expect(panels(html)).toEqual(topics.map(t => t.code))
    for (const t of topics) { const tour = TOUR_BY_CODE[t.code]; for (const part of [tour.label, tour.caption, `href="/learn/${t.code}"`, `href="/visualizer/${planFor(t.code).algo.id}"`]) expect(html).toContain(part) }
    expect(html).toContain('Not played yet'); expect(html).toContain('Honest note')
  })
  it('a link to one topic activates its panel, in any letter case', () => {
    for (const url of ['/showcase/M06?topic=M059', '/showcase/m06?topic=m059']) expect(at(url)).toMatch(/class="show-tile on[^"]*" id="panel-M059" aria-current="step"/)
    expect(at('/showcase/M06')).toMatch(/class="show-tile on[^"]*" id="panel-M057"/)
  })
  it('unknown modules and topics show a way back', () => {
    expect(at('/showcase/M99')).toContain('No module called M99'); expect(at('/showcase/M99')).toContain('href="/showcase"')
    const html = at('/showcase/M01?topic=M059'); expect(html).toContain('No topic called M059'); expect(html).toContain('href="/showcase/M01"')
  })
  it.each(MODULES.map(m => m.id))('%s: every step can be drawn, with its own code line and note', id => {
    stopsOf(id).forEach(({ topic, plan }, k) => {
      const { seg } = RUNS[topic.code]
      for (const f of [0, seg.frames.length >> 1, seg.frames.length - 1]) {
        const html = view(id, c => (c === topic.code ? seg : null), { at: k, frame: f })
        expect(html, topic.code).not.toContain('could not be drawn'); expect(html).toContain(seg.frames[f].note); expect(html).toContain(seg.headline); expect(html).toContain(plan.tour.note)
        expect(html).toMatch(new RegExp(`class="code-line cur"[^>]*><span class="mk"[^>]*>➜</span><span class="ln">${seg.frames[f].line}</span>`))
        for (const a of plan.others) expect(html).toContain(`class="chip" href="/visualizer/${a.id}"`)
      }
    })
  })
  it('a failed run shows an error in its own panel and nothing else breaks', () => {
    const html = view('M06', c => (c === 'M058' ? new Error('It broke.') : RUNS[c].seg), { at: 1 })
    expect(html.match(/This run failed\./g)).toHaveLength(2) // in the panel and in the line below the controls
    expect(html).toContain('It broke.'); expect(panels(html)).toHaveLength(9); expect(html).toContain('href="/learn/M058"')
  })
  it('the end of a module offers the next one', () => {
    expect(view('M06', c => RUNS[c].seg, { at: 8, ended: true, playing: false })).toContain('Next module: M07'); expect(view('M08', c => RUNS[c].seg, { at: 9, ended: true, playing: false })).toContain('That was the last module')
  })
  it('rows of the grid are full for every module size', () => { for (const [n, spans] of [[12, 36], [8, 24], [9, 36], [10, 36]]) expect(Array.from({ length: n }, (_, i) => (wide(i, n) ? 4 : 3)).reduce((a, b) => a + b, 0)).toBe(spans) })
  it('never touches progress: the tour does not use the store', () => {
    for (const f of ['pages/Showcase.tsx', 'pages/ModuleTour.tsx', 'showcase/tour.ts', 'showcase/segments.ts', 'content/showcase.ts']) expect(readFileSync(`src/${f}`, 'utf8'), f).not.toMatch(/store'|markWatched|useStage|useRun/)
  })
  it('stays out of the first download', () => { expect(readFileSync('src/App.tsx', 'utf8')).toMatch(/lazy\(\(\) => import\('\.\/pages\/ModuleTour'\)\)/) })
})

describe('new and extended visualizers', () => {
  const run = (id: string, p = {}, data?: unknown): Trace => runAlgo(id, data as never, p, true, SEED)
  it('supervised: hidden answers never influence the model', () => {
    const pts = ALGO_BY_ID.supervised.presets[0].make(SEED) as { x: number; y: number; label: number }[], a = run('supervised', {}, pts), asked = a.frames.find(f => f.line === 4)!.panels[0]
    if (asked.kind !== 'plane') throw new Error('no plot')
    const hidden = new Set(asked.points!.filter(q => q.label === '?').map(q => `${q.x},${q.y}`)), b = run('supervised', {}, pts.map(q => (hidden.has(`${q.x},${q.y}`) ? { ...q, label: 1 - q.label } : q)))
    const region = (t: Trace) => { const p = t.frames.find(f => f.line === 5)!.panels[0]; return p.kind === 'plane' ? p.region!.cells : [] }
    expect(region(b)).toEqual(region(a)); expect(parseFloat(String(a.metrics!['accuracy on new rows'])) + parseFloat(String(b.metrics!['accuracy on new rows']))).toBeCloseTo(100, 0)
  })
  it('unsupervised: finds the planted strays, and no other direction holds more spread', () => {
    const t = run('unsup'), pts = ALGO_BY_ID.unsup.presets[0].make(SEED) as { x: number; y: number }[], n = pts.length, mx = pts.reduce((s, q) => s + q.x, 0) / n, my = pts.reduce((s, q) => s + q.y, 0) / n
    expect(String(t.frames[4].vars!.flagged).split(', ').map(Number).sort()).toEqual([54, 55, 56])
    const along = (a: number) => pts.reduce((s, q) => s + ((q.x - mx) * Math.cos(a) + (q.y - my) * Math.sin(a)) ** 2, 0), all = along(0) + along(Math.PI / 2), best = Math.max(...Array.from({ length: 720 }, (_, i) => along((i * Math.PI) / 720)))
    expect(parseFloat(String(t.metrics!['share of spread']))).toBeCloseTo((100 * best) / all, 0)
  })
  it('hyperparameters: the best knob is neither the first nor the last one tried', () => { const r = run('knobs').frames.filter(f => f.row).map(f => Number(f.row![3])); expect(r.indexOf(Math.min(...r))).toBeGreaterThan(0); expect(r.indexOf(Math.min(...r))).toBeLessThan(r.length - 1) })
  it('experiment log: same record, same score; another value, another fingerprint', async () => {
    const { fingerprint } = await import('../src/engine/algorithms/basics')
    for (const seed of [1, 4, 9, 30]) { const m = run('tracking', { seed }).metrics!; expect(m.repeated).toBe(m.recorded) }
    expect(fingerprint([1, 2, 3])).toBe(fingerprint([1, 2, 3])); expect(fingerprint([1, 2, 3])).not.toBe(fingerprint([1, 2, 4]))
  })
  it('stratified parts are never further apart than one row allows', () => {
    for (let seed = 1; seed <= 20; seed++) { const m = run('split', { stratify: 'both', seed }).metrics!; expect(parseFloat(String(m['gap stratified']))).toBeLessThanOrEqual(10); expect(parseFloat(String(m['gap stratified']))).toBeLessThanOrEqual(parseFloat(String(m['gap at random'])) + 1e-9) }
  })
  it('polynomial verdicts follow the measured errors', () => {
    const f = run('biasvar').frames.slice(1).map(q => ({ tr: Number(q.vars!.train_err), te: Number(q.vars!.test_err), note: q.note })), low = Math.min(...f.map(q => q.tr))
    f.forEach((q, d) => { if (q.note.includes('Too simple')) expect(q.tr).toBeGreaterThan(1.9 * low); if (q.note.includes('chases noise')) expect(q.te).toBeGreaterThan(Math.min(...f.slice(0, d + 1).map(x => x.te))) })
    expect(f[2].note).toContain('Too simple'); expect(f[10].note).toContain('chases noise')
  })
  it('quantile boosting reports the share it really covers', () => { for (const alpha of [0.2, 0.5, 0.9]) expect(Math.abs(parseFloat(run('gbrt', { loss: 'quantile', alpha }).headline.match(/([\d.]+)% of the points/)![1]) - 100 * alpha)).toBeLessThan(8) })
  it('the confusion matrix has counted every point before a score is computed', () => { const t = run('confusion'), m = t.metrics as Record<string, number>, f = t.frames[t.frames.findIndex(q => q.line === 4) - 1]; expect(f.vars).toEqual({ TP: m.TP, FP: m.FP, FN: m.FN, TN: m.TN }); expect(m.TP + m.FP + m.FN + m.TN).toBe(60) })
})
