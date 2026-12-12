import { useState } from 'react'
import type { Algo, AnyData, GridData, Pt, TableData } from '../engine/types'
import { Grid } from '../viz/Panels'
import { parseBaskets, parsePoints, parseRatings, parseTable, parseValues, toCSV, validGrid } from './parse'
import PointPad from './PointPad'

const HELP: Record<string, string> = {
  labeled: 'One point per line: x, y, class (0–4). Or click on the canvas. A header line is optional.',
  points: 'One point per line: x, y. Or click on the canvas. A header line is optional.',
  values: 'Numbers separated by commas, spaces or new lines. For time series, keep them in time order.',
  table: 'CSV with a header line. Leave a cell empty (or write NaN) for a missing value.',
  transactions: 'One basket per line, items separated by commas.',
  ratings: 'One user per line, one item per column, ratings 1–5. Leave unknown ratings empty or write ?.',
}

/** Lets you replace the preset with your own problem, then sends it back to the visualiser. */
export default function DataEditor({ algo, current, onUse }: { algo: Algo; current: AnyData; onUse: (d: AnyData) => void }) {
  const kind = algo.data
  const initialText = () => {
    if (!current) return ''
    if (kind === 'labeled' || kind === 'points') return toCSV.points(current as Pt[], kind === 'labeled')
    if (kind === 'values') return toCSV.values(current as number[])
    if (kind === 'table') return toCSV.table(current as TableData)
    if (kind === 'transactions') return toCSV.baskets(current as string[][])
    if (kind === 'ratings') return toCSV.ratings(current as (number | null)[][])
    return ''
  }
  const [text, setText] = useState(initialText)
  const [pts, setPts] = useState<Pt[]>(() => (kind === 'labeled' || kind === 'points' ? ((current as Pt[]) ?? []) : []))
  const [grid, setGrid] = useState<GridData>(() => (kind === 'grid' && current ? structuredClone(current as GridData) : { rows: 4, cols: 5, walls: [], pits: [], goal: [0, 4], start: [3, 0] }))
  const [tool, setTool] = useState<'wall' | 'pit' | 'goal' | 'start' | 'empty'>('wall')
  const [err, setErr] = useState<string | null>(null)

  if (kind === 'none') return (
    <div className="card" style={{ padding: 16 }}>
      <p style={{ margin: 0 }}>This visualiser builds its own example so the idea stays clear. Change its settings on the Visualize tab instead; text settings (like the message to classify) accept your own input.</p>
    </div>
  )

  const submit = () => {
    let r: { ok: true; data: AnyData } | { ok: false; error: string }
    if (kind === 'labeled' || kind === 'points') r = parsePoints(text, kind === 'labeled')
    else if (kind === 'values') r = parseValues(text)
    else if (kind === 'table') r = parseTable(text)
    else if (kind === 'transactions') r = parseBaskets(text)
    else if (kind === 'ratings') r = parseRatings(text)
    else { const e = validGrid(grid); r = e ? { ok: false, error: e } : { ok: true, data: grid } }
    if (!r.ok) { setErr(r.error); return }
    setErr(null)
    onUse(r.data)
  }

  if (kind === 'grid') {
    const key = (a: [number, number]) => `${a[0]},${a[1]}`
    const cells = Array.from({ length: grid.rows * grid.cols }, (_, i) => {
      const rc: [number, number] = [Math.floor(i / grid.cols), i % grid.cols]
      const k = key(rc)
      return { kind: grid.walls.some(w => key(w) === k) ? 'wall' as const : grid.pits.some(w => key(w) === k) ? 'pit' as const : key(grid.goal) === k ? 'goal' as const : key(grid.start) === k ? 'start' as const : undefined }
    })
    const click = (r: number, c: number) => {
      const k = `${r},${c}`, g = structuredClone(grid)
      g.walls = g.walls.filter(w => key(w) !== k); g.pits = g.pits.filter(w => key(w) !== k)
      if (tool === 'wall') g.walls.push([r, c]); else if (tool === 'pit') g.pits.push([r, c]); else if (tool === 'goal') g.goal = [r, c]; else if (tool === 'start') g.start = [r, c]
      setGrid(g)
    }
    const resize = (rows: number, cols: number) => setGrid(g => ({ rows, cols, walls: g.walls.filter(w => w[0] < rows && w[1] < cols), pits: g.pits.filter(w => w[0] < rows && w[1] < cols), goal: [Math.min(g.goal[0], rows - 1), Math.min(g.goal[1], cols - 1)], start: [Math.min(g.start[0], rows - 1), Math.min(g.start[1], cols - 1)] }))
    return (
      <div className="editor">
        <div className="panel"><Grid p={{ kind: 'grid', rows: grid.rows, cols: grid.cols, cells }} onCell={click} /></div>
        <div className="card side">
          <p className="hint" style={{ margin: 0 }}>Pick a tool, then click cells to design your own world.</p>
          <div className="chips" role="group" aria-label="Cell tool">
            {(['wall', 'pit', 'goal', 'start', 'empty'] as const).map(t => <button key={t} className="chip" aria-pressed={tool === t} onClick={() => setTool(t)}>{t}</button>)}
          </div>
          <div className="field"><label>Rows <output>{grid.rows}</output></label><input type="range" min={3} max={7} value={grid.rows} onChange={e => resize(+e.target.value, grid.cols)} /></div>
          <div className="field"><label>Columns <output>{grid.cols}</output></label><input type="range" min={3} max={8} value={grid.cols} onChange={e => resize(grid.rows, +e.target.value)} /></div>
          {err && <p className="status err" role="alert" style={{ margin: 0 }}>{err}</p>}
          <button className="btn primary" onClick={submit}>Solve this world</button>
        </div>
      </div>
    )
  }

  const pointsKind = kind === 'labeled' || kind === 'points'
  return (
    <div className="editor">
      <div>
        {pointsKind ? (
          <PointPad pts={pts} labeled={kind === 'labeled'} onChange={p => { setPts(p); setText(toCSV.points(p, kind === 'labeled')) }} />
        ) : (
          <textarea aria-label="Your data" value={text} onChange={e => setText(e.target.value)} spellCheck={false} />
        )}
      </div>
      <div className="card side">
        <p className="hint" style={{ margin: 0 }}>{HELP[kind]}</p>
        {pointsKind && (
          <>
            <label className="hint" htmlFor="csv">Or paste CSV</label>
            <textarea id="csv" value={text} spellCheck={false} onChange={e => { setText(e.target.value); const r = parsePoints(e.target.value, kind === 'labeled'); if (r.ok) setPts(r.data) }} style={{ minHeight: 160 }} />
          </>
        )}
        {err && <p className="status err" role="alert" style={{ margin: 0 }}>{err}</p>}
        <button className="btn primary" onClick={submit}>Run on my data</button>
      </div>
    </div>
  )
}
