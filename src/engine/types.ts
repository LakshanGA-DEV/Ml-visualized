// Core contracts of the engine. Algorithms are pure functions that record
// declarative frames; the UI only knows how to draw these panel kinds.

/** Colour roles. The UI maps them to CSS custom properties. */
export type Tone =
  | 'c0' | 'c1' | 'c2' | 'c3' | 'c4'
  | 'accent' | 'cyan' | 'muted' | 'ink' | 'bad' | 'good'

const CLASS_TONES: Tone[] = ['c0', 'c1', 'c2', 'c3', 'c4']
export const classTone = (k: number): Tone => (k < 0 ? 'muted' : CLASS_TONES[k % CLASS_TONES.length])

export type XY = [number, number]

export interface PPoint {
  x: number
  y: number
  /** class index → colour + shape; -1 or undefined = unlabelled */
  c?: number
  tone?: Tone
  r?: number
  ring?: Tone
  label?: string
  o?: number
}
export interface PLine { x1: number; y1: number; x2: number; y2: number; tone?: Tone; w?: number; dash?: boolean; o?: number }
export interface PPath { pts: XY[]; tone?: Tone; w?: number; dash?: boolean; fill?: boolean; o?: number }
interface PCircle { cx: number; cy: number; r: number; tone?: Tone; dash?: boolean; fill?: boolean; o?: number }
interface PRect { x1: number; y1: number; x2: number; y2: number; tone?: Tone; o?: number; dash?: boolean; fill?: boolean }
interface PText { x: number; y: number; text: string; tone?: Tone; anchor?: 'start' | 'middle' | 'end' }
export const FAINT = 10
interface PRegion {
  nx: number
  ny: number
  /** row-major from bottom-left; class index per cell (-1 = none). Add FAINT for a paler shade, such as an SVM margin. */
  cells: number[]
  o?: number
}
export interface LegendItem { tone: Tone; label: string; c?: number }

export interface PlanePanel {
  kind: 'plane'
  title?: string
  x: XY
  y: XY
  xLabel?: string
  yLabel?: string
  region?: PRegion
  rects?: PRect[]
  paths?: PPath[]
  lines?: PLine[]
  arrows?: PLine[]
  circles?: PCircle[]
  points?: PPoint[]
  texts?: PText[]
  legend?: LegendItem[]
  /** axes that carry no meaning are drawn without numbers and grid lines */
  bare?: 'y' | 'both'
}

export interface TreeNode { id: string; parent?: string; label: string; sub?: string; tone?: Tone; active?: boolean; edge?: string }
export interface TreePanel { kind: 'tree'; title?: string; nodes: TreeNode[] }

export interface HeatPanel {
  kind: 'heat'
  title?: string
  rows: string[]
  cols: string[]
  values: (number | null)[][]
  scale?: 'seq' | 'div' | 'class'
  domain?: XY
  fmt?: number
  texts?: (string | null)[][]
  highlight?: XY[]
  legend?: LegendItem[]
}

export interface GridCell { kind?: 'wall' | 'goal' | 'pit' | 'start'; v?: number; arrow?: 'U' | 'D' | 'L' | 'R' | null }
export interface GridPanel { kind: 'grid'; title?: string; rows: number; cols: number; cells: GridCell[]; agent?: XY; domain?: XY }

interface BarItem { label: string; value: number; tone?: Tone; hi?: boolean }
export interface BarsPanel { kind: 'bars'; title?: string; items: BarItem[]; domain?: XY; fmt?: number }

export interface DendroPanel {
  kind: 'dendro'
  title?: string
  leaves: string[]
  /** scipy-style linkage: ids < n are leaves, n+i is the i-th merge */
  merges: { a: number; b: number; h: number }[]
  active?: number
  cut?: number
}

export interface TablePanel {
  kind: 'table'
  title?: string
  columns: string[]
  rows: (string | number | null)[][]
  hiRows?: number[]
  hiCells?: XY[]
}

/** Fully connected network: weights[l][to][from], drawn as edges coloured by sign and thickened by size. */
export interface NetPanel { kind: 'net'; title?: string; layers: string[][]; weights: number[][][] }

export type Panel = NetPanel | PlanePanel | TreePanel | HeatPanel | GridPanel | BarsPanel | DendroPanel | TablePanel

export interface Frame {
  /** 1-based line in the algorithm's pseudo-code */
  line: number
  note: string
  vars?: Record<string, string | number>
  panels: Panel[]
  /** row appended to the step table (columns live on the trace) */
  row?: (string | number)[]
}

export interface RunResult {
  headline: string
  metrics?: Record<string, string | number>
  columns?: string[]
}

export interface Trace extends RunResult {
  algoId: string
  code: string[]
  frames: Frame[]
  truncated: boolean
  ms: number
}

// ---------- data ----------
type DataKind = 'labeled' | 'points' | 'table' | 'transactions' | 'ratings' | 'grid' | 'values' | 'none'

export interface Pt { x: number; y: number; label?: number }
export interface TableData { columns: string[]; rows: (number | null)[][] }
export interface GridData { rows: number; cols: number; walls: XY[]; goal: XY; pits: XY[]; start: XY }
type Ratings = (number | null)[][]
export type AnyData = Pt[] | TableData | string[][] | Ratings | GridData | number[] | null

// ---------- params ----------
/** Sliders that must follow the data: a coordinate, a distance, or the index of a row. */
type Fit = 'x' | 'y' | 'radius' | 'index'
export type ParamSpec =
  | { key: string; label: string; type: 'range'; min: number; max: number; step: number; default: number; fit?: Fit; hint?: string }
  | { key: string; label: string; type: 'select'; options: { value: string; label: string }[]; default: string; hint?: string }
  | { key: string; label: string; type: 'text'; default: string; hint?: string }
export type Params = Record<string, number | string>

interface Preset { id: string; name: string; make: (seed: number) => AnyData }

interface Complexity {
  time: string
  space: string
  note: string
  /** theoretical growth used to draw the reference curve */
  model: (n: number) => number
  sizes: number[]
  gen: (n: number, seed: number) => AnyData
}

export interface Algo {
  id: string
  name: string
  topics: string[]
  data: DataKind
  params: ParamSpec[]
  presets: Preset[]
  code: string[]
  run: (data: any, p: Params, rec: Rec) => RunResult
  complexity: Complexity
}

/** Frame recorder. Frames are built lazily so benchmarks pay nothing for them. */
export class Rec {
  frames: Frame[] = []
  truncated = false
  constructor(public on = true, public cap = 900) {}
  f(make: () => Frame): void {
    if (!this.on) return
    if (this.frames.length >= this.cap) {
      this.truncated = true
      this.frames[this.frames.length - 1] = make()
      return
    }
    this.frames.push(make())
  }
}
