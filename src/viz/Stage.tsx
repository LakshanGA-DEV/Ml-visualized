// The screen a visualizer plays on, with its step note and playback controls. Used by the Visualizer page and inside lessons.
import { useEffect, useMemo, useRef, useState } from 'react'
import { algosForTopic } from '../engine/registry'
import type { Algo, Frame, TreePanel } from '../engine/types'
import { CodePanel, PlayerBar, stickyPanels, usePlayer, usePlayerKeys, VarsPanel } from '../player/Player'
import type { Run } from '../run'
import { useStore } from '../store'
import { Icon } from '../ui/icons'
import { PanelView } from './Panels'
import type { Slot } from './Plane'

const SLOTS: Record<number, Slot[]> = { 1: ['one'], 2: ['half', 'half'], 3: ['main', 'side', 'side'] }
const leavesOf = (p: TreePanel) => p.nodes.length - new Set(p.nodes.map(n => n.parent).filter(Boolean)).size
const NO_FRAMES: Frame[] = []
export function useStage(algo: Algo, run: Run, autoplay: boolean, code?: string) {
  const frames = run.trace?.frames ?? NO_FRAMES
  const pl = usePlayer(frames.length, run.trace, autoplay)
  const watched = useStore(s => s.markWatched)
  // reaching the last step counts for the lesson it sits in, or for every topic that has this as its main visualizer
  const codes = useMemo(() => (code ? [code] : algo.topics.filter(c => algosForTopic(c)[0] === algo)), [algo, code])
  useEffect(() => { if (frames.length > 1 && pl.i === frames.length - 1) watched(codes) }, [pl.i, frames.length, codes, watched])
  return { frames, pl, frame: frames[pl.i] as Frame | undefined, prev: frames[pl.i - 1] as Frame | undefined }
}
export type StageState = ReturnType<typeof useStage>

export default function Stage({ run, st, keys = true, children }: { run: Run; st: StageState; keys?: boolean; children?: React.ReactNode }) {
  const { frames, pl, frame } = st, box = useRef<HTMLDivElement>(null), [full, setFull] = useState(false)
  const panelsAt = useMemo(() => stickyPanels(frames), [frames])
  usePlayerKeys(pl, frames.length, keys)
  useEffect(() => { const h = () => setFull(document.fullscreenElement === box.current); document.addEventListener('fullscreenchange', h); return () => document.removeEventListener('fullscreenchange', h) }, [])
  const toggleFull = () => { if (document.fullscreenElement) void document.exitFullscreen(); else void box.current?.requestFullscreen?.().catch(() => undefined) }
  const panels = panelsAt[pl.i] ?? []
  return (
    <section className={`stage${full ? ' full' : ''}`} ref={box} aria-label="Visualizer screen">
      <div className="stage-head">
        <span className="live" aria-hidden="true" /><h2>{run.algo.name}</h2>
        <span className={`status${run.error ? ' err' : ''}`} role="status">{run.error ?? (run.busy ? 'Running…' : run.trace ? `${frames.length} steps${run.trace.truncated ? ' (middle steps condensed)' : ''}` : '')}</span>
        {typeof document !== 'undefined' && document.fullscreenEnabled && <button className="btn ghost sm" onClick={toggleFull}><Icon name="expand" size={16} />{full ? 'Exit full screen' : 'Full screen'}</button>}
      </div>
      {run.trace && frame ? (
        <>
          <p className="note" aria-live={pl.playing ? 'off' : 'polite'}><span className="step-no">{pl.i + 1}</span><span>{frame.note}</span></p>
          <div className={`panels n${Math.min(4, panels.length)}${panels.some(p => p.kind === 'tree' && leavesOf(p) > 5) ? ' big-tree' : ''}`}>
            {panels.length ? panels.map((p, k) => <PanelView key={k} p={p} slot={SLOTS[panels.length]?.[k] ?? 'side'} />) : <p className="empty-note">This step has no picture yet. Press play or step forward.</p>}
          </div>
          <PlayerBar pl={pl} count={frames.length} />
          {children}
        </>
      ) : !run.error && <div className="stage-wait" role="status"><span className="loading-bar" />Preparing the first run…</div>}
    </section>
  )
}

export function CodeAndVars({ run, st }: { run: Run; st: StageState }) {
  if (!run.trace || !st.frame) return null
  return <><CodePanel code={run.trace.code} line={st.frame.line} prevLine={st.prev?.line} /><VarsPanel frame={st.frame} prev={st.prev} /></>
}
