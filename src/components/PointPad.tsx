// Click to place points. Uses the same look as the visualiser so what you draw is what runs.
import { useMemo, useState } from 'react'
import { extent } from '../engine/math'
import type { Pt, XY } from '../engine/types'
import Plane from '../viz/Plane'

const ML = 46, MR = 12, MT = 10, MB = 36

export default function PointPad({ pts, labeled, onChange }: { pts: Pt[]; labeled: boolean; onChange: (p: Pt[]) => void }) {
  const [cls, setCls] = useState(0)
  const dom = useMemo(() => {
    const e = pts.length >= 2 ? extent(pts, 0.2) : { x: [-5, 5] as XY, y: [-5, 5] as XY }
    return { x: [Math.min(e.x[0], -1), Math.max(e.x[1], 1)] as XY, y: [Math.min(e.y[0], -1), Math.max(e.y[1], 1)] as XY }
  }, [pts.length === 0]) // freeze the frame while drawing so points don't jump

  const add = (e: React.MouseEvent<HTMLDivElement>) => {
    const svg = e.currentTarget.querySelector('svg')
    if (!svg) return
    const b = svg.getBoundingClientRect()
    const W = svg.viewBox.baseVal.width, H = svg.viewBox.baseVal.height
    const sx = ((e.clientX - b.left) / b.width) * W, sy = ((e.clientY - b.top) / b.height) * H
    if (sx < ML || sx > W - MR || sy < MT || sy > H - MB) return
    const x = dom.x[0] + ((sx - ML) / (W - ML - MR)) * (dom.x[1] - dom.x[0])
    const y = dom.y[1] - ((sy - MT) / (H - MT - MB)) * (dom.y[1] - dom.y[0])
    if (pts.length >= 400) return
    onChange([...pts, { x: Math.round(x * 100) / 100, y: Math.round(y * 100) / 100, label: labeled ? cls : undefined }])
  }

  return (
    <div>
      {labeled && (
        <div className="chips" role="group" aria-label="Class for new points" style={{ marginBottom: 8 }}>
          {[0, 1, 2, 3, 4].map(c => (
            <button key={c} className="chip" aria-pressed={cls === c} onClick={() => setCls(c)}>
              <svg width="10" height="10" aria-hidden="true"><circle cx="5" cy="5" r="5" fill={`var(--c${c})`} /></svg> class {c}
            </button>
          ))}
        </div>
      )}
      <div className="pad panel" onClick={add} role="application" aria-label="Click to add a point">
        <Plane p={{ kind: 'plane', x: dom.x, y: dom.y, points: pts.map(q => ({ x: q.x, y: q.y, c: labeled ? q.label ?? 0 : -1, tone: labeled ? undefined : 'c0' })) }} />
      </div>
      <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
        <button className="btn" onClick={() => onChange(pts.slice(0, -1))} disabled={!pts.length}>Undo last point</button>
        <button className="btn ghost" onClick={() => onChange([])} disabled={!pts.length}>Clear</button>
        <span className="hint" style={{ alignSelf: 'center' }}>{pts.length} point{pts.length === 1 ? '' : 's'}</span>
      </div>
    </div>
  )
}
