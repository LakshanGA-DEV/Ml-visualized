import { scaleLinear } from 'd3-scale'
import { memo, useId, useMemo, useState } from 'react'
import { FAINT, type LegendItem, type PlanePanel } from '../engine/types'
import { classColor, shapePath, toneVar } from './tone'
import { useWidth } from './useWidth'

const MARGINS = [46, 12, 10, 36], NO_MARGINS = [0, 0, 0, 0]

const fmtTick = (v: number) => (Math.abs(v) >= 1000 ? `${v / 1000}k` : String(Math.round(v * 1000) / 1000))

/** Join neighbouring cells of one class into a single rectangle: far fewer SVG nodes per frame. */
export function regionRuns({ nx, cells }: NonNullable<PlanePanel['region']>) {
  const runs: { c: number; i: number; j: number; len: number }[] = []
  cells.forEach((c, k) => {
    if (c < 0) return
    const i = k % nx, j = Math.floor(k / nx), last = runs[runs.length - 1]
    if (last && last.j === j && last.c === c && last.i + last.len === i) last.len++
    else runs.push({ c, i, j, len: 1 })
  })
  return runs
}

/** Where a picture sits on the screen: alone, one of two, the main one of three, or a small one beside it. */
export type Slot = 'one' | 'half' | 'main' | 'side'
const SHAPE: Record<Slot, number> = { one: 0.6, half: 0.9, main: 0.86, side: 0.62 }
/** Height for a picture of width `w`: readable, but leaving room for the heading, the note and the controls. */
export function fitHeight(w: number, slot: Slot = 'one') {
  const room = typeof window === 'undefined' ? 400 : Math.max(270, window.innerHeight - 470)
  return Math.round(Math.min(slot === 'side' ? Math.max(150, room / 2 - 36) : room, Math.max(180, w * SHAPE[slot])))
}

export function Legend({ items }: { items: LegendItem[] }) {
  return (
    <div className="legend">
      {items.map((l, i) => (
        <span key={i}>
          <svg width="12" height="12" viewBox="-6 -6 12 12" aria-hidden="true">{l.c !== undefined && shapePath(l.c, 4.5) ? <path d={shapePath(l.c, 4.5) as string} fill={toneVar(l.tone)} /> : <circle r="4.5" fill={toneVar(l.tone)} />}</svg>
          {l.label}
        </span>
      ))}
    </div>
  )
}

/** With `height` the picture is a bare thumbnail of exactly that height: no axis numbers, margins or legend. */
function Plane({ p, slot, height }: { p: PlanePanel; slot?: Slot; height?: number }) {
  const thumb = height !== undefined, [ML, MR, MT, MB] = thumb ? NO_MARGINS : MARGINS
  const clip = useId().replace(/:/g, '')
  const [wrap, cw] = useWidth<HTMLDivElement>()
  const W = Math.max(thumb ? 80 : 240, cw), H = height ?? fitHeight(W, slot)
  const [tip, setTip] = useState<{ x: number; y: number; text: string } | null>(null)
  const { xs, ys } = useMemo(() => {
    const safe = (d: [number, number]): [number, number] => (d[1] - d[0] > 1e-9 && Number.isFinite(d[0]) && Number.isFinite(d[1]) ? d : [d[0] - 1, d[0] + 1])
    return { xs: scaleLinear().domain(safe(p.x)).range([ML, W - MR]), ys: scaleLinear().domain(safe(p.y)).range([H - MB, MT]) }
  }, [p.x, p.y, W, H, ML, MR, MT, MB])
  const X = (v: number) => xs(v), Y = (v: number) => ys(v)
  const pw = W - ML - MR, ph = H - MT - MB
  // a thumbnail has room for a label only where no earlier one stands
  const named = useMemo(() => {
    const at: [number, number][] = []
    return (p.points ?? []).map(q => { if (!q.label || !thumb) return !!q.label; const x = xs(q.x), y = ys(q.y), free = at.every(([a, b]) => Math.abs(a - x) > 56 || Math.abs(b - y) > 14); if (free) at.push([x, y]); return free })
  }, [p.points, thumb, xs, ys])

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!p.points?.length || !wrap.current) return
    const svg = e.currentTarget.getBoundingClientRect()
    const sx = ((e.clientX - svg.left) / svg.width) * W, sy = ((e.clientY - svg.top) / svg.height) * H
    let best = -1, bd = 14 * 14
    p.points.forEach((pt, i) => { const d = (X(pt.x) - sx) ** 2 + (Y(pt.y) - sy) ** 2; if (d < bd) { bd = d; best = i } })
    if (best < 0) { setTip(null); return }
    const pt = p.points[best]
    const box = wrap.current.getBoundingClientRect()
    setTip({ x: e.clientX - box.left + 12, y: e.clientY - box.top - 30, text: `(${+pt.x.toFixed(3)}, ${+pt.y.toFixed(3)})${pt.c !== undefined && pt.c >= 0 ? `  class ${pt.c}` : ''}${pt.label ? `  ${pt.label}` : ''}` })
  }

  return (
    <div ref={wrap} style={{ position: 'relative' }}>
      {!thumb && p.legend && p.legend.length > 1 && <Legend items={p.legend} />}
      <svg className="viz-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={p.title ?? 'plot'} onMouseMove={onMove} onMouseLeave={() => setTip(null)}>
        <defs>
          <clipPath id={clip}><rect x={ML} y={MT} width={pw} height={ph} /></clipPath>
          <marker id={`${clip}-arrow`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="var(--gold)" /></marker>
        </defs>
        <rect className="plot-bg" x={ML} y={MT} width={pw} height={ph} rx={4} />
        <g className="grid">
          {p.bare !== 'both' && xs.ticks(6).map(t => <line key={`gx${t}`} x1={X(t)} x2={X(t)} y1={MT} y2={H - MB} />)}
          {!p.bare && ys.ticks(5).map(t => <line key={`gy${t}`} y1={Y(t)} y2={Y(t)} x1={ML} x2={W - MR} />)}
        </g>
        <g clipPath={`url(#${clip})`}>
          {p.region && (
            <g className="region" opacity={p.region.o ?? 0.15} shapeRendering="crispEdges">
              {regionRuns(p.region).map(({ c, i, j, len }) => {
                const cw = pw / p.region!.nx, ch = ph / p.region!.ny
                const faint = c >= FAINT, over = faint ? 0 : 0.8 // overlap hides hairline gaps, but would show as stripes where shading is see-through
                return <rect key={`${i},${j}`} x={ML + i * cw} y={H - MB - (j + 1) * ch} width={len * cw + over} height={ch + over} fill={classColor(c % FAINT)} opacity={faint ? 0.4 : undefined} />
              })}
            </g>
          )}
          {p.rects?.map((r, i) => (
            <rect key={`r${i}`} x={X(Math.min(r.x1, r.x2))} y={Y(Math.max(r.y1, r.y2))} width={Math.abs(X(r.x2) - X(r.x1))} height={Math.abs(Y(r.y1) - Y(r.y2))}
              fill={r.fill ? toneVar(r.tone, 'muted') : 'none'} fillOpacity={r.fill ? r.o ?? 0.12 : 0} stroke={r.fill ? 'none' : toneVar(r.tone, 'muted')} strokeWidth={2} strokeDasharray={r.dash ? '5 4' : undefined} opacity={r.fill ? 1 : r.o ?? 1} />
          ))}
          {p.circles?.map((c, i) => (
            <ellipse key={`c${i}`} cx={X(c.cx)} cy={Y(c.cy)} rx={Math.abs(X(c.cx + c.r) - X(c.cx))} ry={Math.abs(Y(c.cy + c.r) - Y(c.cy))}
              fill={c.fill ? toneVar(c.tone) : 'none'} fillOpacity={c.fill ? c.o ?? 0.15 : 0} stroke={toneVar(c.tone)} strokeWidth={1.5} strokeDasharray={c.dash ? '5 4' : undefined} />
          ))}
          {p.paths?.map((pa, i) => pa.pts.length > 1 && (
            <path key={`p${i}`} d={`M${pa.pts.map(([a, b]) => `${X(a).toFixed(1)},${Y(b).toFixed(1)}`).join('L')}${pa.fill ? 'Z' : ''}`}
              fill={pa.fill ? toneVar(pa.tone) : 'none'} fillOpacity={pa.fill ? pa.o ?? 0.2 : 0} stroke={pa.fill && !pa.w ? 'none' : toneVar(pa.tone)} strokeWidth={pa.w ?? 2} strokeOpacity={pa.fill ? 1 : pa.o ?? 1} strokeDasharray={pa.dash ? '6 5' : undefined} strokeLinejoin="round" strokeLinecap="round" />
          ))}
          {p.lines?.map((l, i) => thumb ? ( // as a path, because a browser can glide a path from step to step but not a line
            <path key={`l${i}`} d={`M${X(l.x1).toFixed(1)},${Y(l.y1).toFixed(1)}L${X(l.x2).toFixed(1)},${Y(l.y2).toFixed(1)}`} fill="none" stroke={toneVar(l.tone, 'muted')} strokeWidth={l.w ?? 1.5} strokeDasharray={l.dash ? '5 4' : undefined} opacity={l.o ?? 1} strokeLinecap="round" />
          ) : (
            <line key={`l${i}`} x1={X(l.x1)} y1={Y(l.y1)} x2={X(l.x2)} y2={Y(l.y2)} stroke={toneVar(l.tone, 'muted')} strokeWidth={l.w ?? 1.5} strokeDasharray={l.dash ? '5 4' : undefined} opacity={l.o ?? 1} strokeLinecap="round" />
          ))}
          {p.arrows?.map((l, i) => (
            <line key={`a${i}`} x1={X(l.x1)} y1={Y(l.y1)} x2={X(l.x2)} y2={Y(l.y2)} stroke="var(--gold)" strokeWidth={2} markerEnd={`url(#${clip}-arrow)`} />
          ))}
          {p.points?.map((pt, i) => {
            const r = pt.r ?? 4, cx = X(pt.x), cy = Y(pt.y)
            const fill = pt.tone ? toneVar(pt.tone) : classColor(pt.c)
            const d = pt.c !== undefined ? shapePath(pt.c, r) : null
            const stroke = pt.ring ? toneVar(pt.ring) : 'var(--plot)'
            const sw = pt.ring ? 2.2 : 1.6
            return (
              <g key={`pt${i}`} transform={`translate(${cx.toFixed(1)},${cy.toFixed(1)})`} opacity={pt.o ?? 1}>
                {d ? <path d={d} fill={fill} stroke={stroke} strokeWidth={sw} /> : <circle r={r} fill={fill} stroke={stroke} strokeWidth={sw} />}
                {named[i] && <text className="lbl" x={cx > W - 60 ? -r - 3 : r + 3} y={cy < MT + r + 14 ? r + 9 : -r - 1} textAnchor={cx > W - 60 ? 'end' : undefined} fontSize={11}>{pt.label}</text>}
              </g>
            )
          })}
          {p.texts?.map((t, i) => <text key={`t${i}`} x={X(t.x)} y={Y(t.y)} textAnchor={t.anchor ?? 'start'} fill={toneVar(t.tone)} fontSize={13}>{t.text}</text>)}
        </g>
        {!thumb && <g className="axis">
          <line x1={ML} x2={W - MR} y1={H - MB} y2={H - MB} />
          <line x1={ML} x2={ML} y1={MT} y2={H - MB} />
          {p.bare !== 'both' && xs.ticks(6).map(t => <text key={`tx${t}`} x={X(t)} y={H - MB + 15} textAnchor="middle">{fmtTick(t)}</text>)}
          {!p.bare && ys.ticks(5).map(t => <text key={`ty${t}`} x={ML - 6} y={Y(t) + 4} textAnchor="end">{fmtTick(t)}</text>)}
          {p.xLabel && <text x={ML + pw / 2} y={H - 4} textAnchor="middle">{p.xLabel}</text>}
          {p.yLabel && <text transform={`translate(12 ${MT + ph / 2}) rotate(-90)`} textAnchor="middle">{p.yLabel}</text>}
        </g>}
      </svg>
      {tip && <div className="tooltip" style={{ left: tip.x, top: tip.y }}>{tip.text}</div>}
    </div>
  )
}
export default memo(Plane)
