// One stroke icon set, drawn on a 24 × 24 grid.
import type { ReactNode } from 'react'

const P: Record<string, ReactNode> = {
  home: <><path d="M3 11.2 12 3.6l9 7.6" /><path d="M5.6 9.6V20h4.6v-5.4h3.6V20h4.6V9.6" /></>,
  layers: <><path d="m12 3 9 4.6-9 4.6-9-4.6z" /><path d="m3 12.2 9 4.6 9-4.6" /><path d="m3 16.6 9 4.6 9-4.6" /></>,
  play: <><circle cx="12" cy="12" r="9" /><path d="M10 8.4v7.2l5.8-3.6z" /></>,
  data: <><ellipse cx="12" cy="5.6" rx="7.6" ry="2.8" /><path d="M4.4 5.6v12.8c0 1.5 3.4 2.8 7.6 2.8s7.6-1.3 7.6-2.8V5.6" /><path d="M4.4 9.9c0 1.5 3.4 2.8 7.6 2.8s7.6-1.3 7.6-2.8M4.4 14.2c0 1.5 3.4 2.8 7.6 2.8s7.6-1.3 7.6-2.8" /></>,
  flask: <><path d="M9 3h6M10 3v6.2L4.4 18.6A1.6 1.6 0 0 0 5.8 21h12.4a1.6 1.6 0 0 0 1.4-2.4L14 9.2V3" /><path d="M7.4 15.4h9.2" /></>,
  book: <><path d="M12 6.4C10 4.8 6.600 4.200 3 4.600V18.600c3.600-.4 7 .2 9 1.800 2-1.600 5.400-2.200 9-1.800V4.600c-3.600-.4-7 .2-9 1.800z" /><path d="M12 6.4v14" /></>,
  code: <><path d="m7.400 7.600-4.900 4.400 4.900 4.400M16.600 7.600l4.900 4.400-4.900 4.400M13.800 5l-3.600 14" /></>,
  search: <><circle cx="10.600" cy="10.600" r="6.900" /><path d="m15.800 15.800 5.400 5.400" /></>,
  terminal: <><path d="m5.400 7 5 5-5 5M13 17.400h6" /></>,
  bell: <><path d="M6 10.200a6 6 0 0 1 12 0c0 4.800 2 6.400 2 6.400H4s2-1.600 2-6.400z" /><path d="M10 19.800a2.200 2.200 0 0 0 4 0" /></>,
  bars: <><path d="M5 20v-6M12 20V9M19 20V4" /></>,
  sparkle: <><path d="M9.600 5.400 11 9.800l4.400 1.400L11 12.600l-1.400 4.400-1.400-4.400-4.400-1.400 4.400-1.400z" /><path d="m17.600 3 .8 2.400 2.400.8-2.400.8-.8 2.400-.8-2.400-2.400-.8 2.400-.8zM18 15l.7 1.900 1.900.7-1.900.7-.7 1.900-.7-1.900-1.900-.7 1.900-.7z" /></>,
  pad: <><path d="M7.400 7h9.200c2.800 0 4 1.800 4.600 5l.7 3.900c.4 2.500-2.600 3.700-4 1.700L16.200 15H7.800l-1.700 2.600c-1.400 2-4.400.8-4-1.700L2.800 12c.6-3.200 1.800-5 4.600-5z" /><path d="M8 9.400v3.200M6.400 11h3.200M15.400 10h.01M17.600 12h.01" /></>,
  start: <path d="M7 4.200v15.600L19.600 12z" fill="currentColor" strokeLinejoin="round" />,
  pause: <path d="M8 5v14M16 5v14" strokeWidth="3.600" />,
  next: <path d="M6 5v14l9.600-7zM19 5v14" fill="currentColor" />,
  previous: <path d="M18 5v14L8.400 12zM5 5v14" fill="currentColor" />,
  forward: <path d="m9 5 7 7-7 7" />,
  back: <path d="m15 5-7 7 7 7" />,
  arrow: <path d="M4 12h15.400M13.600 6.200 19.400 12l-5.800 5.800" />,
  check: <path d="m4.800 12.600 4.800 4.800L19.400 7.200" />,
  flame: <path d="M12 21c-4 0-6.600-2.700-6.600-6.200 0-3.900 3-5.300 4.300-9.800 2.700 1.300 3.800 3.500 3.800 5.600.8-.5 1.300-1.300 1.500-2.300 2 1.700 3.600 3.900 3.600 6.500C18.600 18.300 16 21 12 21z" />,
  target: <><circle cx="12" cy="12" r="8.800" /><circle cx="12" cy="12" r="4.600" /><circle cx="12" cy="12" r=".8" /></>,
  expand: <path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5" />,
  download: <path d="M12 3.600v11.600M7 10.600l5 5 5-5M4 20h16" />,
  menu: <path d="M4 6.600h16M4 12h16M4 17.400h16" />,
  close: <path d="m5.600 5.600 12.800 12.800M18.400 5.600 5.600 18.400" />,
  link: <><path d="M9.800 14.200a4 4 0 0 0 5.700 0l3.300-3.300a4 4 0 0 0-5.700-5.700l-1.200 1.200" /><path d="M14.200 9.800a4 4 0 0 0-5.700 0l-3.300 3.300a4 4 0 0 0 5.700 5.700l1.200-1.200" /></>,
  refresh: <path d="M19.600 12a7.600 7.600 0 1 1-2.300-5.400M19.800 3.400v4.200h-4.200" />,
  repeat: <path d="M4 11V9.400A3.400 3.400 0 0 1 7.400 6H19M15.600 2.600 19 6l-3.400 3.400M20 13v1.600a3.400 3.400 0 0 1-3.400 3.400H5M8.400 21.400 5 18l3.400-3.400" />,
}
export type IconName = keyof typeof P
export function Icon({ name, size = 22, w = 1.7 }: { name: string; size?: number; w?: number }) {
  return <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={w} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{P[name]}</svg>
}

/** The waveform mark next to the name. */
export function Logo({ size = 62 }: { size?: number }) {
  return (
    <svg width={size} height={size * 0.66} viewBox="0 0 66 44" fill="none" aria-hidden="true">
      <defs><linearGradient id="lg" x1="0" x2="1"><stop offset="0" stopColor="#4aa8ff" /><stop offset=".45" stopColor="#8d7bff" /><stop offset="1" stopColor="#ff5ad6" /></linearGradient></defs>
      <path d="M2 24c3-3 4-3 6 0s4 3 6-2c3-8 5-18 9-18 5 0 5 30 10 30 4 0 4-20 9-20 4 0 4 24 9 24 3 0 4-8 7-8 2 0 3 2 4 4" stroke="url(#lg)" strokeWidth="3.200" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

/** Pictures on the six concept cards. */
export function ConceptArt({ kind }: { kind: string }) {
  const dot = (x: number, y: number, c?: string, r = 5) => <circle key={`${x},${y}`} cx={x} cy={y} r={r} fill={c ?? 'currentColor'} />
  const line = (a: number[], b: number[]) => <path key={`${a}-${b}`} d={`M${a}L${b}`} stroke="currentColor" strokeWidth="2.200" />
  const art: Record<string, ReactNode> = {
    regression: <><path d="M8 4v66h104" stroke="currentColor" opacity=".55" strokeWidth="1.600" /><path d="M13 64 38 47 68 30 106 7" stroke="currentColor" strokeWidth="3.400" fill="none" />{dot(38, 47, undefined, 6)}{dot(68, 30, undefined, 6)}{dot(106, 7, undefined, 5.500)}{dot(13, 64, undefined, 4)}</>,
    classification: <>{[[28, 12], [46, 24], [10, 38], [30, 36], [48, 46], [24, 60]].map(([x, y]) => dot(x, y, '#ff3fc4', 6))}{[[84, 12], [60, 24], [74, 34], [98, 40], [80, 54], [50, 38]].map(([x, y], i) => dot(x, y, '#19e0ff', i === 5 ? 3 : 5.500))}</>,
    clustering: <><circle cx="36" cy="48" r="23" stroke="currentColor" strokeWidth="2.200" fill="none" /><circle cx="86" cy="26" r="23" stroke="#19d8ff" strokeWidth="2.200" fill="none" />{[[28, 41], [43, 40], [30, 55], [44, 54]].map(([x, y]) => dot(x, y, undefined, 6))}{[[79, 19], [93, 19], [79, 33], [93, 33]].map(([x, y]) => dot(x, y, '#19d8ff', 5.500))}{dot(41, 12, undefined, 4)}{dot(82, 62, '#19d8ff', 4)}</>,
    dimension: <g stroke="currentColor" strokeWidth="2.800" fill="none" strokeLinejoin="round"><path d="M60 5 89 21v32L60 69 31 53V21z" /><path d="M31 21 60 37l29-16M60 37v32M60 5v32M31 53l29-16 29 16" /></g>,
    neural: <>{[[22, 24], [50, 9], [84, 16], [14, 46], [46, 56], [74, 58], [102, 40]].flatMap((a, i, A) => A.slice(i + 1).filter(b => Math.hypot(a[0] - b[0], a[1] - b[1]) < 62).map(b => <path key={`${a}-${b}`} d={`M${a}L${b}`} stroke="currentColor" strokeWidth="1.100" opacity=".55" />))}{[[22, 24], [50, 9], [84, 16], [14, 46], [46, 56], [74, 58], [102, 40]].map(([x, y]) => <circle key={`${x}`} cx={x} cy={y} r="8" fill="#2b1f86" stroke="currentColor" strokeWidth="2.600" />)}</>,
    trees: <>{line([60, 14], [30, 54])}{line([60, 14], [90, 54])}{line([42, 38], [78, 38])}{[[60, 13], [30, 56], [90, 56]].map(([x, y]) => <circle key={x} cx={x} cy={y} r="9" fill="#3a0b14" stroke="currentColor" strokeWidth="3" />)}{[[43, 37], [77, 37]].map(([x, y]) => <circle key={x} cx={x} cy={y} r="6" fill="#3a0b14" stroke="currentColor" strokeWidth="2.600" />)}</>,
  }
  return <svg className="concept-art" viewBox="0 0 120 76" fill="none" aria-hidden="true">{art[kind]}</svg>
}
