import { Component, memo, useState, type ReactNode } from 'react'
import type { BarsPanel, DendroPanel, GridPanel, HeatPanel, Panel, TablePanel, TreePanel } from '../engine/types'
import Plane from './Plane'
import { divScale, seqScale, toneVar, valueScale } from './tone'
import { useWidth } from './useWidth'

const fmt = (v: number, d = 3) => String(Math.round(v * 10 ** d) / 10 ** d)

// ---------------- bars (horizontal, zero baseline) ----------------
export function Bars({ p }: { p: BarsPanel }) {
  const [hover, setHover] = useState(-1)
  const [ref, cw] = useWidth<HTMLDivElement>(560)
  const vals = p.items.map(i => i.value)
  const lo = p.domain ? p.domain[0] : Math.min(0, ...vals), hi = p.domain ? p.domain[1] : Math.max(0, ...vals)
  const span = hi - lo || 1
  const LW = 92, W = Math.max(280, cw), RW = 58, rowH = 22, H = p.items.length * rowH + 6
  const X = (v: number) => LW + ((Math.max(lo, Math.min(hi, v)) - lo) / span) * (W - LW - RW)
  const z = X(0)
  return (
    <div ref={ref}>
    <svg className="viz-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={p.title ?? 'bar chart'}>
      <line x1={z} x2={z} y1={0} y2={H} stroke="var(--line)" />
      {p.items.map((it, i) => {
        const y = 3 + i * rowH, x1 = Math.min(z, X(it.value)), w = Math.max(1, Math.abs(X(it.value) - z))
        return (
          <g key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(-1)}>
            <rect x={0} y={y} width={W} height={rowH} fill="transparent" />
            <text x={LW - 8} y={y + 15} textAnchor="end" fontSize={12} fill="var(--chalk-2)">{it.label.length > 13 ? `${it.label.slice(0, 12)}…` : it.label}</text>
            <rect x={x1} y={y + 3} width={w} height={rowH - 7} rx={3} fill={toneVar(it.tone, 'c0')} opacity={hover === -1 || hover === i ? 1 : 0.55} stroke={it.hi ? 'var(--gold)' : 'none'} strokeWidth={2} />
            <text x={it.value >= 0 ? X(it.value) + 6 : X(it.value) - 6} y={y + 15} textAnchor={it.value >= 0 ? 'start' : 'end'} fontSize={11.5} fill="var(--chalk)" fontFamily="var(--mono)">{fmt(it.value, p.fmt ?? 3)}</text>
          </g>
        )
      })}
    </svg>
    </div>
  )
}

// ---------------- heatmap ----------------
export function Heat({ p }: { p: HeatPanel }) {
  const flat = p.values.flat().filter((v): v is number => v !== null && Number.isFinite(v))
  const d: [number, number] = p.domain ?? [Math.min(...flat, 0), Math.max(...flat, 1)]
  const color = (v: number | null) => {
    if (v === null || !Number.isFinite(v)) return 'transparent'
    if (p.scale === 'class') return v >= 1 ? 'var(--c1)' : 'var(--c0)'
    if (p.scale === 'div') return divScale(d)(v)
    return seqScale(d)(v)
  }
  const hi = new Set((p.highlight ?? []).map(([r, c]) => `${r},${c}`))
  const compact = p.cols.length > 16
 const legend = p.legend && (
    <div className="legend">{p.legend.map((l, i) => <span key={i}><svg width="12" height="12" aria-hidden="true"><rect width="12" height="12" rx="2" fill={toneVar(l.tone)} /></svg>{l.label}</span>)}</div>
  )
  return (
    <>
    {legend}
    <div className="heat" style={{ gridTemplateColumns: `minmax(46px, max-content) repeat(${p.cols.length}, minmax(${compact ? 8 : 30}px, 1fr))` }} role="table" aria-label={p.title ?? 'heatmap'}>
      <span />
      {p.cols.map((c, j) => <span key={`h${j}`} className="hl" role="columnheader">{c}</span>)}
      {p.rows.map((r, i) => (
        <div key={`r${i}`} style={{ display: 'contents' }} role="row">
          <span className="hl" style={{ justifyContent: 'flex-end', paddingRight: 6 }} role="rowheader">{r}</span>
          {p.values[i].map((v, j) => {
            const t = p.texts?.[i]?.[j]
            return (
              <span key={j} role="cell" className={`hc${hi.has(`${i},${j}`) ? ' hi' : ''}`} style={{ background: color(v), minHeight: compact ? 22 : 28 }} title={`${p.rows[i]}, ${p.cols[j] || `#${j}`}: ${t ?? (v === null ? 'empty' : fmt(v, p.fmt ?? 2))}`}>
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
export function Tree({ p }: { p: TreePanel }) {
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
  const BW = 104, BH = 38, GX = 112, GY = 64
  const W = Math.max(leaf * GX, 220), H = (maxD + 1) * GY
  const byId = Object.fromEntries(p.nodes.map(n => [n.id, n]))
  return (
    <svg className="viz-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="decision tree" style={{ maxHeight: 420 }}>
      {p.nodes.filter(n => n.parent).map(n => {
        const a = pos[n.parent as string], b = pos[n.id]
        const ax = a.x * GX + GX / 2, ay = a.y * GY + BH + 4, bx = b.x * GX + GX / 2, by = b.y * GY + 4
        return (
          <g key={`e${n.id}`}>
            <path d={`M${ax},${ay}C${ax},${(ay + by) / 2} ${bx},${(ay + by) / 2} ${bx},${by}`} fill="none" stroke="var(--line)" strokeWidth={1.5} />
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
            <rect x={x} y={y} width={BW} height={BH} rx={5} fill={leafNode ? 'var(--sq-light)' : 'var(--night)'} stroke={n.active ? 'var(--gold)' : 'var(--line)'} strokeWidth={n.active ? 2.5 : 1} />
            <text x={x + BW / 2} y={y + 16} textAnchor="middle" fontSize={11.5} fill="var(--chalk)" fontFamily="var(--mono)">{n.label}</text>
            {n.sub && <text x={x + BW / 2} y={y + 30} textAnchor="middle" fontSize={10} fill="var(--chalk-3)">{n.sub}</text>}
          </g>
        )
      })}
    </svg>
  )
}

// ---------------- dendrogram ----------------
export function Dendro({ p }: { p: DendroPanel }) {
  const n = p.leaves.length
  const merged = new Set<number>()
  p.merges.forEach(m => { merged.add(m.a); merged.add(m.b) })
  const roots = [...Array.from({ length: n }, (_, i) => i), ...p.merges.map((_, i) => n + i)].filter(id => !merged.has(id))
  const order: number[] = []
  const walk = (id: number) => { if (id < n) order.push(id); else { const m = p.merges[id - n]; walk(m.a); walk(m.b) } }
  roots.forEach(walk)
  const W = 600, H = 300, ML = 40, MB = 28, MT = 10
  const maxH = Math.max(...p.merges.map(m => m.h), 1e-6) * 1.08
  const xOf: Record<number, number> = {}
  order.forEach((leafId, i) => (xOf[leafId] = ML + (i + 0.5) * ((W - ML - 10) / n)))
  const hOf: Record<number, number> = {}
  const Y = (h: number) => H - MB - (h / maxH) * (H - MB - MT)
  p.merges.forEach((m, i) => { xOf[n + i] = (xOf[m.a] + xOf[m.b]) / 2; hOf[n + i] = m.h })
  const hy = (id: number) => Y(id < n ? 0 : hOf[id])
  return (
    <svg className="viz-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="dendrogram">
      <g className="axis"><line x1={ML} x2={ML} y1={MT} y2={H - MB} />{[0, 0.25, 0.5, 0.75, 1].map(f => <text key={f} x={ML - 5} y={Y(f * maxH) + 4} textAnchor="end">{fmt(f * maxH, 2)}</text>)}</g>
      {p.merges.map((m, i) => {
        const active = i === p.active
        const c = active ? 'var(--gold)' : 'var(--c0)'
        return <path key={i} d={`M${xOf[m.a]},${hy(m.a)}V${Y(m.h)}H${xOf[m.b]}V${hy(m.b)}`} fill="none" stroke={c} strokeWidth={active ? 3 : 1.8} />
      })}
      {order.map(id => <text key={id} x={xOf[id]} y={H - MB + 14} textAnchor="middle" fontSize={10.5} fill="var(--chalk-2)">{p.leaves[id]}</text>)}
      {p.cut !== undefined && <line x1={ML} x2={W - 10} y1={Y(p.cut)} y2={Y(p.cut)} stroke="var(--bad)" strokeDasharray="6 4" strokeWidth={1.5} />}
    </svg>
  )
}

// ---------------- grid world ----------------
const ARROW = { U: '↑', D: '↓', L: '←', R: '→' }
export function Grid({ p, onCell }: { p: GridPanel; onCell?: (r: number, c: number) => void }) {
  const d = p.domain ?? [-1, 1]
  const sc = valueScale(d)
  return (
    <div className={`gw${onCell ? ' editable' : ''}`} style={{ gridTemplateColumns: `repeat(${p.cols}, 1fr)` }} role="grid" aria-label="grid world">
      {p.cells.map((c, i) => {
        const r = Math.floor(i / p.cols), col = i % p.cols
        const bg = c.kind === 'goal' ? 'rgba(62,207,142,.55)' : c.kind === 'pit' ? 'rgba(239,100,97,.55)' : c.v !== undefined ? sc(c.v) : 'var(--sq-dark)'
        const agent = p.agent && p.agent[0] === r && p.agent[1] === col
        const El = onCell ? 'button' : 'div'
        return (
          <El key={i} className={`cell${c.kind === 'wall' ? ' wall' : ''}`} style={{ background: bg, border: onCell ? '1px solid var(--line)' : 0 }} role="gridcell" onClick={onCell ? () => onCell(r, col) : undefined} aria-label={`row ${r} column ${col} ${c.kind ?? ''}`}>
            {c.kind !== 'wall' && c.v !== undefined && c.kind !== 'goal' && c.kind !== 'pit' && <span>{fmt(c.v, 2)}</span>}
            {c.arrow && <span className="arrow">{ARROW[c.arrow]}</span>}
            {c.kind && c.kind !== 'wall' && <span className="tag">{c.kind}</span>}
            {agent && <span className="agent" aria-label="agent">♞</span>}
          </El>
        )
      })}
    </div>
  )
}

// ---------------- table ----------------
export function Table({ p }: { p: TablePanel }) {
  const hiR = new Set(p.hiRows ?? []), hiC = new Set((p.hiCells ?? []).map(([a, b]) => `${a},${b}`))
  return (
    <div className="tbl-wrap">
      <table className="tbl">
        <thead><tr>{p.columns.map((c, i) => <th key={i}>{c}</th>)}</tr></thead>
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

function PanelViewInner({ p }: { p: Panel }) {
  const body = (() => {
    switch (p.kind) {
      case 'plane': return <Plane p={p} />
      case 'bars': return <Bars p={p} />
      case 'heat': return <Heat p={p} />
      case 'tree': return <Tree p={p} />
      case 'dendro': return <Dendro p={p} />
      case 'grid': return <Grid p={p} />
      case 'table': return <Table p={p} />
    }
  })()
  return (
    <figure className="panel" style={{ margin: 0 }}>
      {p.title && <figcaption className="panel-title">{p.title}</figcaption>}
      <PanelBoundary>{body}</PanelBoundary>
    </figure>
  )
}
export const PanelView = memo(PanelViewInner)
