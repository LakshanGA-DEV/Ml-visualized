import { Component, memo, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import type { BarsPanel, DendroPanel, GridPanel, HeatPanel, NetPanel, Panel, TablePanel, TreePanel } from '../engine/types'
import Plane, { fitHeight, type Slot } from './Plane'
import { divScale, HEX, inkOn, seqScale, toneVar, valueScale } from './tone'
import { useWidth } from './useWidth'

const fmt = (v: number, d = 3) => String(Math.round(v * 10 ** d) / 10 ** d)

// ---------------- bars (horizontal, zero baseline) ----------------
function Bars({ p, slot = 'one', height }: { p: BarsPanel; slot?: Slot; height?: number }) {
  const [hover, setHover] = useState(-1)
  const [ref, cw] = useWidth<HTMLDivElement>(560)
  const vals = p.items.map(i => i.value), n = p.items.length
  const lo = p.domain ? p.domain[0] : Math.min(0, ...vals), hi = p.domain ? p.domain[1] : Math.max(0, ...vals)
  const span = hi - lo || 1
  // a few bars grow to fill the space, many bars shrink until all of them fit on the screen
  const W = Math.max(height ? 110 : 260, cw), rowH = height ? Math.min(46, (height - 6) / n) : Math.max(7, Math.min(slot === 'side' ? 24 : 40, Math.max(fitHeight(W, slot) - 30, 60) / n)), dense = rowH < 15, fs = Math.min(14, Math.max(11.5, rowH * 0.52))
  const LW = Math.min(118, Math.max(dense ? 34 : 40, Math.max(...p.items.map(i => Math.min(13, i.label.length))) * fs * (height ? 0.66 : 0.56) + 14)), RW = dense ? 10 : 62, NW = !dense && Math.min(...vals) < 0 ? 52 : 0, H = n * rowH + 6
  const X = (v: number) => LW + NW + ((Math.max(lo, Math.min(hi, v)) - lo) / span) * (W - LW - NW - RW)
  const z = X(0), every = dense ? Math.ceil(16 / rowH) : 1
  return (
    <div ref={ref}>
    <svg className="viz-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${p.title ?? 'bar chart'}: ${p.items.slice(0, 40).map(i => `${i.label} ${fmt(i.value, p.fmt ?? 3)}`).join(', ')}`}>
      <line x1={z} x2={z} y1={0} y2={H} stroke="var(--axis)" />
      {p.items.map((it, i) => {
        const y = 3 + i * rowH, x1 = Math.min(z, X(it.value)), w = Math.max(1, Math.abs(X(it.value) - z)), base = y + rowH / 2 + fs * 0.36
        return (
          <g key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(-1)}>
            <title>{`${it.label}: ${fmt(it.value, p.fmt ?? 3)}`}</title>
            <rect x={0} y={y} width={W} height={rowH} fill="transparent" />
            {i % every === 0 && <text x={LW - 8} y={base} textAnchor="end" fontSize={fs} fill="var(--chalk-2)">{it.label.length > 13 ? `${it.label.slice(0, 12)}…` : it.label}</text>}
            <rect x={x1} y={y + rowH * 0.13} width={w} height={rowH * 0.74} rx={Math.min(4, rowH / 4)} fill={toneVar(it.tone, 'c0')} opacity={hover === -1 || hover === i ? 1 : 0.55} stroke={it.hi ? 'var(--gold)' : 'none'} strokeWidth={2} />
            {!dense && <text x={it.value >= 0 ? X(it.value) + 6 : X(it.value) - 6} y={base} textAnchor={it.value >= 0 ? 'start' : 'end'} fontSize={fs} fill="var(--chalk)" fontFamily="var(--mono)">{fmt(it.value, p.fmt ?? 3)}</text>}
          </g>
        )
      })}
    </svg>
    </div>
  )
}

// ---------------- heatmap ----------------
function Heat({ p, height }: { p: HeatPanel; height?: number }) {
  const flat = p.values.flat().filter((v): v is number => v !== null && Number.isFinite(v))
  const d: [number, number] = p.domain ?? [Math.min(...flat, 0), Math.max(...flat, 1)]
  const color = (v: number | null) => {
    if (v === null || !Number.isFinite(v)) return 'transparent'
    if (p.scale === 'class') return v >= 1 ? HEX.c1 : HEX.c0
    if (p.scale === 'div') return divScale(d)(v)
    return seqScale(d)(v)
  }
  const hi = new Set((p.highlight ?? []).map(([r, c]) => `${r},${c}`))
  const [ref, cw] = useWidth<HTMLDivElement>(560), cell = (cw - 56) / p.cols.length
  const compact = cell < 28 // no room for numbers: colour only, with the value in the tooltip
  const legend = p.legend && (
    <div className="legend">{p.legend.map((l, i) => <span key={i}><svg width="12" height="12" aria-hidden="true"><rect width="12" height="12" rx="2" fill={toneVar(l.tone)} /></svg>{l.label}</span>)}</div>
  )
  return (
    <>
    {!height && legend}
    <div ref={ref} className={`heat${compact ? ' compact' : ''}`} style={{ gridTemplateColumns: `minmax(${compact ? 20 : 46}px, max-content) repeat(${p.cols.length}, minmax(0, 1fr))` }} role="table" aria-label={p.title ?? 'heatmap'}>
      <div style={{ display: 'contents' }} role="row">
        <span role="columnheader"><span className="sr-only">row</span></span>
        {p.cols.map((c, j) => <span key={`h${j}`} className="hl" role="columnheader" aria-label={c || `column ${j}`}>{cell < 15 && j % 5 ? '' : c}</span>)}
      </div>
      {p.rows.map((r, i) => (
        <div key={`r${i}`} style={{ display: 'contents' }} role="row">
          <span className="hl" style={{ justifyContent: 'flex-end', paddingRight: 6 }} role="rowheader">{r}</span>
          {p.values[i].map((v, j) => {
            const t = p.texts?.[i]?.[j]
            return (
              <span key={j} role="cell" className={`hc${hi.has(`${i},${j}`) ? ' hi' : ''}`} style={{ background: color(v), color: inkOn(color(v)), minHeight: height ? Math.max(4, (height - 20) / p.rows.length - 3) : compact ? Math.max(12, Math.min(24, cell)) : Math.min(76, Math.max(28, 190 / p.rows.length)) }} title={`${p.rows[i]}, ${p.cols[j] || `#${j}`}: ${t ?? (v === null ? 'empty' : fmt(v, p.fmt ?? 2))}`}>
                {compact ? '' : t ?? (v === null ? '' : fmt(v, p.fmt ?? 2))}
              </span>
            )
          })}
        </div>
      ))}
    </div>
    </>
  )
}

// ---------------- tree ----------------
function Tree({ p, height }: { p: TreePanel; height?: number }) {
  const kids: Record<string, string[]> = {}
  p.nodes.forEach(n => { if (n.parent) (kids[n.parent] ??= []).push(n.id) })
  const root = p.nodes.find(n => !n.parent)
  if (!root) return null
  const pos: Record<string, { x: number; y: number }> = {}
  let leaf = 0, maxD = 0
  const place = (id: string, depth: number): number => {
    maxD = Math.max(maxD, depth)
    const ch = kids[id] ?? []
    const x = ch.length ? ch.map(c => place(c, depth + 1)).reduce((a, b) => a + b, 0) / ch.length : leaf++
    pos[id] = { x, y: depth }
    return x
  }
  place(root.id, 0)
  // boxes only as wide as their text, so deep trees stay readable
  const chars = Math.max(...p.nodes.map(n => Math.max(n.label.length, (n.sub?.length ?? 0) * 0.8))), BW = Math.max(58, Math.min(150, chars * 7.2 + 14)), BH = 38, GX = BW + 8, GY = 64
  const W = Math.max(leaf * GX, 220), H = (maxD + 1) * GY
  const byId = Object.fromEntries(p.nodes.map(n => [n.id, n]))
  return (
    <svg className="viz-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="decision tree" style={{ maxHeight: height ?? 420 }}>
      {p.nodes.filter(n => n.parent).map(n => {
        const a = pos[n.parent as string], b = pos[n.id]
        const ax = a.x * GX + GX / 2, ay = a.y * GY + BH + 4, bx = b.x * GX + GX / 2, by = b.y * GY + 4
        return (
          <g key={`e${n.id}`}>
            <path d={`M${ax},${ay}C${ax},${(ay + by) / 2} ${bx},${(ay + by) / 2} ${bx},${by}`} fill="none" stroke="var(--axis)" strokeWidth={1.8} />
            {n.edge && <text x={(ax + bx) / 2 + (bx < ax ? -8 : 8)} y={(ay + by) / 2} fontSize={10.5} fill="var(--chalk-3)" textAnchor="middle">{n.edge}</text>}
          </g>
        )
      })}
      {Object.entries(pos).map(([id, q]) => {
        const n = byId[id]
        const x = q.x * GX + (GX - BW) / 2, y = q.y * GY + 4
        const leafNode = !kids[id]
        return (
          <g key={id}>
            <rect x={x} y={y} width={BW} height={BH} rx={5} fill={leafNode ? 'var(--leaf)' : 'var(--node)'} stroke={n.active ? 'var(--gold)' : leafNode ? 'var(--c2)' : 'var(--c0)'} strokeWidth={n.active ? 2.8 : 1.4} />
            <text x={x + BW / 2} y={y + 16} textAnchor="middle" fontSize={11.5} fill="var(--chalk)" fontFamily="var(--mono)">{n.label}</text>
            {n.sub && <text x={x + BW / 2} y={y + 30} textAnchor="middle" fontSize={10} fill="var(--chalk-3)">{n.sub}</text>}
          </g>
        )
      })}
    </svg>
  )
}

// ---------------- dendrogram ----------------
function Dendro({ p, slot, height }: { p: DendroPanel; slot?: Slot; height?: number }) {
  const [ref, cw] = useWidth<HTMLDivElement>(560)
  const n = p.leaves.length
  const merged = new Set<number>()
  p.merges.forEach(m => { merged.add(m.a); merged.add(m.b) })
  const roots = [...Array.from({ length: n }, (_, i) => i), ...p.merges.map((_, i) => n + i)].filter(id => !merged.has(id))
  const order: number[] = []
  const walk = (id: number) => { if (id < n) order.push(id); else { const m = p.merges[id - n]; walk(m.a); walk(m.b) } }
  roots.forEach(walk)
  const W = Math.max(height ? 110 : 260, cw), H = height ?? fitHeight(W, slot), ML = height ? 4 : 40, MB = height ? 20 : 28, MT = 10
  const maxH = Math.max(...p.merges.map(m => m.h), 1e-6) * 1.08
  const xOf: Record<number, number> = {}
  order.forEach((leafId, i) => (xOf[leafId] = ML + (i + 0.5) * ((W - ML - 10) / n)))
  const hOf: Record<number, number> = {}
  const Y = (h: number) => H - MB - (h / maxH) * (H - MB - MT)
  p.merges.forEach((m, i) => { xOf[n + i] = (xOf[m.a] + xOf[m.b]) / 2; hOf[n + i] = m.h })
  const hy = (id: number) => Y(id < n ? 0 : hOf[id])
  return (
    <div ref={ref}><svg className="viz-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="dendrogram">
      <g className="axis"><line x1={ML} x2={ML} y1={MT} y2={H - MB} />{!height && [0, 0.25, 0.5, 0.75, 1].map(f => <text key={f} x={ML - 5} y={Y(f * maxH) + 4} textAnchor="end">{fmt(f * maxH, 2)}</text>)}</g>
      {p.merges.map((m, i) => {
        const active = i === p.active
        const c = active ? 'var(--gold)' : 'var(--c0)'
        return <path key={i} d={`M${xOf[m.a]},${hy(m.a)}V${Y(m.h)}H${xOf[m.b]}V${hy(m.b)}`} fill="none" stroke={c} strokeWidth={active ? 3 : 1.8} />
      })}
      {order.map(id => <text key={id} x={xOf[id]} y={H - MB + 14} textAnchor="middle" fontSize={12} fill="var(--chalk-2)">{p.leaves[id]}</text>)}
      {p.cut !== undefined && <line x1={ML} x2={W - 10} y1={Y(p.cut)} y2={Y(p.cut)} stroke="var(--bad)" strokeDasharray="6 4" strokeWidth={1.5} />}
    </svg></div>
  )
}

// ---------------- grid world ----------------
const ARROW = { U: '↑', D: '↓', L: '←', R: '→' }
export function Grid({ p, onCell, height }: { p: GridPanel; onCell?: (r: number, c: number) => void; height?: number }) {
  const d = p.domain ?? [-1, 1]
  const sc = valueScale(d)
  return (
    <div className={`gw${onCell ? ' editable' : ''}`} style={{ gridTemplateColumns: `repeat(${p.cols}, 1fr)`, '--ar': (p.cols * p.cols) / p.cells.length, ...(height ? { width: `min(100%, ${Math.round((height * p.cols * p.cols) / p.cells.length)}px)` } : {}) } as CSSProperties} role="grid" aria-label="grid world">
      {Array.from({ length: Math.ceil(p.cells.length / p.cols) }, (_, r) => <div key={r} style={{ display: 'contents' }} role="row">{p.cells.slice(r * p.cols, (r + 1) * p.cols).map((c, col) => {
        const bg = c.kind === 'goal' ? '#0f9d63' : c.kind === 'pit' ? '#b3264a' : c.v !== undefined ? sc(c.v) : 'var(--node)'
        const agent = p.agent && p.agent[0] === r && p.agent[1] === col
        const El = onCell ? 'button' : 'div'
        return (
          <El key={col} className={`cell${c.kind === 'wall' ? ' wall' : ''}`} style={{ background: bg, border: onCell ? '1px solid var(--line)' : 0 }} role="gridcell" onClick={onCell ? () => onCell(r, col) : undefined} aria-label={`row ${r} column ${col} ${c.kind ?? ''}`}>
            {c.kind !== 'wall' && c.v !== undefined && c.kind !== 'goal' && c.kind !== 'pit' && <span>{fmt(c.v, 2)}</span>}
            {c.arrow && <span className="arrow">{ARROW[c.arrow]}</span>}
            {c.kind && c.kind !== 'wall' && <span className="tag">{c.kind}</span>}
            {agent && <span className="agent" role="img" aria-label="agent" />}
          </El>
        )
      })}</div>)}
    </div>
  )
}

// ---------------- network ----------------
function Net({ p, slot, height }: { p: NetPanel; slot?: Slot; height?: number }) {
  const [ref, cw] = useWidth<HTMLDivElement>(420), W = Math.max(200, cw), H = height ?? Math.max(fitHeight(W, slot), 130), most = Math.max(...p.layers.map(l => l.length)), R = Math.max(7, Math.min(14, (H - 10) / most / 2 - 1.5)), top = Math.max(...p.weights.flat(2).map(Math.abs), 1e-9)
  const at = (l: number, i: number) => [24 + (l * (W - 48)) / (p.layers.length - 1), H / 2 + (i - (p.layers[l].length - 1) / 2) * Math.min(48, (H - 8) / p.layers[l].length)]
  return (
    <>
      {!height && <div className="legend"><span><i className="swatch" style={{ background: 'var(--c0)' }} />positive weight</span><span><i className="swatch" style={{ background: 'var(--c1)' }} />negative weight</span></div>}
      <div ref={ref}><svg className="viz-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={p.title ?? 'neural network'}>
        {p.weights.flatMap((M, l) => M.flatMap((row, to) => row.map((w, from) => { const [x1, y1] = at(l, from), [x2, y2] = at(l + 1, to), a = Math.abs(w) / top; return <line key={`${l}-${to}-${from}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke={w >= 0 ? 'var(--c0)' : 'var(--c1)'} strokeWidth={0.6 + 5 * a} opacity={0.25 + 0.7 * a} /> })))}
        {p.layers.flatMap((names, l) => names.map((name, i) => { const [x, y] = at(l, i); return <g key={`${l}-${i}`}><circle cx={x} cy={y} r={R} fill="var(--node)" stroke="var(--c3)" strokeWidth={2} /><text x={x} y={y + 4} textAnchor="middle" fontSize={Math.max(9, Math.min(11.5, R))} fill="var(--chalk)">{name}</text></g> }))}
      </svg></div>
    </>
  )
}

// ---------------- table ----------------
/** Shrinks its content until it fits a box of `height`, so a thumbnail never scrolls or cuts anything off. */
function Fit({ height, children }: { height: number; children: ReactNode }) {
  const [box, w] = useWidth<HTMLDivElement>(260), inner = useRef<HTMLDivElement>(null), [k, setK] = useState(1)
  useLayoutEffect(() => { const el = inner.current; if (el) setK(Math.min(1, w / el.offsetWidth, height / el.offsetHeight)) }, [w, height, children])
  return <div ref={box} style={{ height, overflow: 'hidden', position: 'relative' }}><div ref={inner} style={{ position: 'absolute', left: '50%', top: '50%', translate: '-50% -50%', scale: String(k), width: 'max-content' }}>{children}</div></div>
}
const THUMB_ROWS = 6, THUMB_COLS = 6
/** The rows a thumbnail has room for: those around the highlighted ones, or the first few. */
export function thumbRows(p: TablePanel): { p: TablePanel; rest: number } {
  const n = p.rows.length, wide = p.columns.length - THUMB_COLS
  if (wide > 1) return thumbRows({ ...p, columns: [...p.columns.slice(0, THUMB_COLS - 1), '…'], rows: p.rows.map(r => [...r.slice(0, THUMB_COLS - 1), '…']) })
  if (n <= THUMB_ROWS + 1) return { p, rest: 0 }
  const marked = [...(p.hiRows ?? []), ...(p.hiCells ?? []).map(c => c[0])], from = marked.length ? Math.max(0, Math.min(n - THUMB_ROWS, Math.min(...marked) - 1)) : 0
  return { rest: n - THUMB_ROWS, p: { ...p, rows: p.rows.slice(from, from + THUMB_ROWS), hiRows: p.hiRows?.map(r => r - from), hiCells: p.hiCells?.map(([r, c]) => [r - from, c]) } }
}
function Table({ p, height }: { p: TablePanel; height?: number }) {
  if (!height) return <TableBody p={p} />
  const t = thumbRows(p)
  return <Fit height={height}><TableBody p={t.p} />{t.rest > 0 && <p className="tbl-rest">and {t.rest} more rows</p>}</Fit>
}
function TableBody({ p }: { p: TablePanel }) {
  const hiR = new Set(p.hiRows ?? []), hiC = new Set((p.hiCells ?? []).map(([a, b]) => `${a},${b}`))
  return (
    <div className="tbl-wrap">
      <table className="tbl">
        <thead><tr>{p.columns.map((c, i) => <th key={i}>{c || <span className="sr-only">row</span>}</th>)}</tr></thead>
        <tbody>
          {p.rows.map((row, i) => (
            <tr key={i} className={hiR.has(i) ? 'hi' : ''}>
              {row.map((v, j) => <td key={j} className={hiC.has(`${i},${j}`) ? 'hi' : ''}>{v === null ? '' : String(v)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/** One broken panel shows a message instead of taking the whole page down. */
class PanelBoundary extends Component<{ children: ReactNode }, { err: string | null }> {
  state = { err: null as string | null }
  static getDerivedStateFromError(e: Error) { return { err: e.message } }
  render() { return this.state.err ? <p className="empty-note">This picture could not be drawn ({this.state.err}). The step note and table are still correct.</p> : this.props.children }
}

/** `height` asks for a thumbnail of that height (the concept tours); without it a picture chooses its own size. */
function PanelViewInner({ p, slot, height }: { p: Panel; slot?: Slot; height?: number }) {
  const body = (() => {
    switch (p.kind) {
      case 'plane': return <Plane p={p} slot={slot} height={height} />
      case 'net': return <Net p={p} slot={slot} height={height} />
      case 'bars': return <Bars p={p} slot={slot} height={height} />
      case 'heat': return <Heat p={p} height={height} />
      case 'tree': return <Tree p={p} height={height} />
      case 'dendro': return <Dendro p={p} slot={slot} height={height} />
      case 'grid': return <Grid p={p} height={height} />
      case 'table': return <Table p={p} height={height} />
    }
  })()
  return (
    <figure className={`panel k-${p.kind}`}>
      {p.title && <figcaption className="panel-title">{p.title}</figcaption>}
      <PanelBoundary>{body}</PanelBoundary>
    </figure>
  )
}
export const PanelView = memo(PanelViewInner)
