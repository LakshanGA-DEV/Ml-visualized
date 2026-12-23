# Architecture and workflow

## 1. Design goals

1. **Never freeze.** Every computation happens in a Web Worker. The UI only receives finished traces and replays them.
2. **One engine, many topics.** An algorithm is a pure function that records frames. Renderers are generic.
3. **Your data is first-class.** The same path runs presets and user input, so "solve my problem" is not a separate feature.
4. **Honest numbers.** Benchmarks time the real code on the user's device. Tests compare results with scikit-learn, SciPy and pandas.

## 2. Data flow for one run

```
user changes a slider
  → useRun() debounces 180 ms and builds { algoId, data, params, seed }
  → engine.run() uses "latest wins" scheduling: while one run is in flight, a newer request
    replaces any queued one, so dragging a slider never builds a backlog of stale work
  → the request is posted to the worker and an 8 s watchdog starts
  → worker: registry.runAlgo()
       specsFor()             fit eps, query and index sliders to the scale of the data
       sanitizeParams()       clamp numbers, reject unknown options
       algo.run(data, p, rec) records Frames through rec.f(() => frame)
       compactFrames()        rounds drawing coordinates so traces stay small
  → Trace { code, frames, columns, headline, metrics, ms, truncated }
  → main thread keeps only the latest request's answer (stale ones are dropped)
  → usePlayer() replays frames; stickyPanels() reuses the last picture for frames without panels
```

If the watchdog fires, the worker is terminated and recreated, and the UI tells you how to make the run smaller. A run can never lock the tab. Complexity benchmarks run in a second worker, so measuring never delays the visualiser.

When settings change while you are looking at the final step, the new run opens on its final step too; otherwise it restarts and autoplays (unless the system asks for reduced motion).

## 3. Contracts (src/engine/types.ts)

| Type | Purpose |
|---|---|
| `Algo` | id, name, topic codes, data kind, params, presets, pseudo-code lines, `run`, `complexity` |
| `Frame` | `line` (1-based code line), `note`, `vars`, optional table `row`, `panels` |
| `Panel` | `plane`, `tree`, `heat`, `grid`, `bars`, `dendro`, `table` |
| `Rec` | lazy frame recorder with a cap of 900 frames; `on = false` for benchmarks |
| `Complexity` | Big-O strings, a growth model `n → cost`, benchmark sizes and a data generator |

Frames are built lazily (`rec.f(() => ({ ... }))`), so benchmarks run the identical code path without paying for drawing data.

### Data on any scale

- `autoScaler` (`models.ts`) standardises features only when their mean or spread would upset gradient descent or a kernel. Weights are converted back, so plots and equations stay in the user's units. When it is active the first step says so.
- A slider spec with `fit: 'x' | 'y' | 'radius' | 'index'` keeps its written range for the built-in examples and is recalculated for data on another scale. A value saved for the old scale falls back to the new default.
- Two-class methods use `binaryLabels`: the highest class is positive, the rest negative, and its `note` tells the user when that merges classes. `logisticClassifier` switches to one-vs-rest for three or more.

## 4. Rendering

- `Plane`: scatter, lines, paths, filled bands, rectangles, ellipses, arrows and decision regions, with nearest-point tooltips. Classes get both a colour and a shape (circle, square, triangle, diamond, cross), so identity never relies on colour alone.
- `Bars`: horizontal bars with a zero baseline (handles negative coefficients).
- `Heat`: sequential, diverging or class colouring, with optional per-cell text.
- `Tree` / `Dendro`: tidy tree layout and dendrogram with cut line.
- `Grid`: value-shaded grid world with policy arrows; a ♞ marks the agent.
- `Table`: highlighted rows and cells.

SVGs measure their container (`useWidth`) and draw at true pixel width, so text stays readable on phones.

The categorical palette was checked with a colour-vision-deficiency validator against the `#141a2e` surface. The first three slots pass all-pairs; slots 4 and 5 always carry a distinct shape.

## 5. Adding a visualiser

1. Write an `Algo` in the right `src/engine/algorithms/*.ts` file. Export it; the registry picks up every exported `Algo`.
2. List the topic codes it teaches in `topics`; the first code is where the Problem Lab links.
3. Record frames with `rec.f(() => ({ line, note, vars, row, panels }))`. Keep `row.length === columns.length`.
4. Add presets (seeded generators) and a `complexity` block. Use `sizes: []` when a benchmark would be meaningless.
5. If scikit-learn or SciPy has the same algorithm, add it to `tests/reference/generate.py` and `tests/reference.test.ts`.
6. `npm run check`: the smoke test runs every preset, checks line numbers, row widths and that no number is NaN or infinite.

## 6. Performance and quality guards

| Guard | Where |
|---|---|
| Same answers as scikit-learn, SciPy and pandas on shared data | `tests/reference.test.ts` |
| Fixed bugs stay fixed | `tests/behaviour.test.ts` |
| Every default trace < 500 KB and < 1 s to compute | `tests/robustness.test.ts` |
| No crash, hang, NaN or ∞ on tiny, duplicate, one-class, huge-number or max-setting inputs | `tests/robustness.test.ts` |
| Every page, every topic summary and every visualiser tab renders | `tests/render.test.tsx` |
| KaTeX (~260 kB) loads only when a summary is opened; the topic page code is prefetched when you hover a square | `components/TeX.tsx`, `pages/Board.tsx` |
| A broken panel shows a message instead of breaking the page | `PanelBoundary` in `viz/Panels.tsx` |
| Muted text meets 4.5:1 contrast on every surface | `--chalk-3` in `styles/app.css` |

## 7. Delivery workflow

```
feature branch → PR → GitHub Actions (npm ci, audit, lint, test, build)
             → merge to main → same checks → is Pages on? → upload dist → deploy to GitHub Pages
```

`vite.config.ts` uses `base: './'` and the router uses hash URLs, so the built site works under any Pages path.

## 8. Known limits

- Visualisers favour small, readable inputs: up to 400 points, 600 values, 60 table rows.
- Some advanced topics use simplified from-scratch versions (see README). The summaries give the real library syntax.
- Progress lives in `localStorage`, so it is per browser and per device. Backup and restore move it by hand.
- The main thread also loads the engine registry (for parameter and preset metadata), so engine code ships twice: once in the page chunk and once in the worker. Splitting metadata from run code would remove the duplicate.
- 22 of the 58 visualisers have a reference library check; the rest rely on the general tests.
- The drawing pad needs a pointer. Pasting CSV is the keyboard route to the same data.
