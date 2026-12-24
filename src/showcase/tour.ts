// The clock of a tour: which panel is active, which step it shows and when the next one is due.
// It knows nothing about React or algorithms, only how many steps each panel has.

/** Milliseconds at normal speed: time to arrive, time to read the result, and a steady beat in between. */
export const HOLD = { first: 2200, last: 2800, failed: 2800, step: 1100, quick: 420, budget: 15000 }
/** Long runs play faster, so a panel takes about 15 seconds between its first and its last step. */
export const stepTime = (n: number) => Math.max(HOLD.quick, Math.min(HOLD.step, HOLD.budget / Math.max(1, n - 2)))
export const SPEEDS = [0.5, 1, 1.5, 2, 3]
export const LOADING = 0, FAILED = -1

export interface TourState {
  at: number
  frame: number
  playing: boolean
  /** the last panel has finished; Play starts over */
  ended: boolean
  /** showing a final step that was not played yet (reduced motion): Play starts this panel from its first step */
  resting: boolean
  /** panels that were played to their last step */
  done: boolean[]
  speed: number
}

export class Tour {
  private s: TourState
  private steps: number[]
  private timer: ReturnType<typeof setTimeout> | undefined
  private on = false
  private listeners = new Set<() => void>()

  constructor(count: number, private calm = false, at = 0, speed = 1) {
    this.steps = new Array(count).fill(LOADING)
    this.s = { at, frame: 0, playing: !calm, ended: false, resting: calm, done: new Array(count).fill(false), speed }
  }

  get = () => this.s
  subscribe = (f: () => void) => { this.listeners.add(f); return () => { this.listeners.delete(f) } }

  start() {
    this.on = true
    document.addEventListener('visibilitychange', this.schedule)
    this.schedule()
  }
  stop() {
    this.on = false
    document.removeEventListener('visibilitychange', this.schedule)
    clearTimeout(this.timer)
  }

  private set(p: Partial<TourState>) {
    this.s = { ...this.s, ...p }
    this.listeners.forEach(f => f())
    this.schedule()
  }

  /** One timer at a time. None while paused, while the tab is hidden, or while the active panel is still loading. */
  private schedule = () => {
    clearTimeout(this.timer)
    const { at, frame, playing, speed } = this.s, n = this.steps[at]
    if (!this.on || !playing || n === LOADING || document.hidden) return
    const ms = n === FAILED ? HOLD.failed : frame >= n - 1 ? HOLD.last : frame === 0 ? HOLD.first : stepTime(n)
    this.timer = setTimeout(this.tick, ms / speed)
  }

  private tick = () => {
    const { at, frame } = this.s, n = this.steps[at]
    if (frame < n - 1) return this.set({ frame: frame + 1 })
    const done = this.s.done.map((d, i) => d || (i === at && n > 0))
    if (at < this.steps.length - 1) this.set({ at: at + 1, frame: 0, done })
    else this.set({ playing: false, ended: true, done })
  }

  /** Tell the tour that a panel has `n` steps, or FAILED. */
  setSteps(i: number, n: number) {
    if (this.steps[i] === n) return
    this.steps[i] = n
    if (i === this.s.at) this.set(this.s.resting ? { frame: Math.max(0, n - 1) } : {})
  }

  play() {
    if (this.s.ended) this.restart()
    else this.set({ playing: true, resting: false, ...(this.s.resting ? { frame: 0 } : {}) })
  }
  pause() { this.set({ playing: false }) }
  toggle = () => (this.s.playing ? this.pause() : this.play())

  /** Jump to a panel. It starts from its first step, or rests on its last one when motion is reduced and nothing plays. */
  go = (i: number) => {
    const at = Math.max(0, Math.min(this.steps.length - 1, i)), resting = this.calm && !this.s.playing
    this.set({ at, ended: false, resting, frame: resting ? Math.max(0, this.steps[at] - 1) : 0 })
  }
  /** A click on a panel: go there and play it. With reduced motion it only shows the panel. */
  pick = (i: number) => { this.go(i); if (!this.calm) this.play() }
  next = () => this.go(this.s.at + 1)
  previous = () => this.go(this.s.at - 1)
  restart = () => this.set({ at: 0, frame: 0, playing: true, ended: false, resting: false, done: this.s.done.map(() => false) })

  jump = (frame: number) => { if (this.steps[this.s.at] > 0) this.set({ frame: Math.max(0, Math.min(this.steps[this.s.at] - 1, frame)), playing: false, ended: false, resting: false }) }
  step = (d: number) => this.jump(this.s.frame + d)
  setSpeed = (speed: number) => this.set({ speed })
  /** The system setting can change while the page is open. */
  setCalm(calm: boolean) { this.calm = calm; if (calm) this.pause() }
}
