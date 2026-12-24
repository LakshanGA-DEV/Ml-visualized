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

If the watchdog fires, the worker is terminated and recreated, and the UI tells you how to make the run smaller. A run can never lock the tab. Complexity benchmarks and experiments run in a second worker, so measuring never delays the visualizer. Experiments send one partial result per model and can be stopped.

When settings change while you are looking at the final step, the new run opens on its final step too; otherwise it restarts and autoplays (unless the system asks for reduced motion).

### Concept tours

```
/showcase/M06?topic=M059
  → planFor(code)        visualizer from the registry, plus the example, settings and steps from content/showcase.ts
  → SegmentCache.load()  a run from this session, or a new one through engine.enqueue()
  → toSegment()          fill in pictures (stickyPanels), choose the panels, sample the steps
  → Tour                 one timer: which panel, which step, when the next one is due
  → TourView             draws the panels, the controls and the shared code window from plain values
```

- **Queue.** `enqueue()` runs jobs one after another in the same worker. A waiting `run()` always goes first and only ever replaces another `run()`, so the Visualizer keeps "latest wins". Jobs that are no longer needed leave the line through an `AbortSignal`.
- **Loading.** The active topic is loaded first, then only the next one. With reduced motion every panel shows its final picture, so the rest of the module follows one by one. All 85 runs are never computed at once.
- **Cache.** 24 sampled runs, two of the largest modules (2 × 12). The one unused for longest is dropped. Failed runs are not kept.
- **Sampling.** Runs of up to 24 steps are played whole. Longer ones keep the first and the last step, every step where the code line or a number of the final result changes, and evenly spaced steps until there are at least 24.
- **Pace.** The first step stays 2.2 s and the last 2.8 s. The steps between share about 15 s, but none is shorter than 0.42 s or longer than 1.1 s. The timer stops while the tab is hidden.
- **Failure.** An error stays in its own panel and the tour moves on after 2.8 s.
- **Progress.** The tours do not use the store. Watching a tour never counts as watching a visualizer.
- `PanelView` takes a `height` for these thumbnails. Without it, pictures size themselves as before.

`content/showcase.ts` has one entry per topic: label, caption and honest note, and where the default run would not show the topic, other settings with the reason. `docs/showcase-coverage.md` is generated from it.

## 3. Contracts (src/engine/types.ts)

| Type | Purpose |
|---|---|
| `Algo` | id, name, topic codes, data kind, params, presets, pseudo-code lines, `run`, `complexity` |
| `Frame` | `line` (1-based code line), `note`, `vars`, optional table `row`, `panels` |
| `Panel` | `plane`, `tree`, `net`, `heat`, `grid`, `bars`, `dendro`, `table` |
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
- `Grid`: value-shaded grid world with policy arrows; a gold ball marks the agent.
- `Table`: highlighted rows and cells.
- `Net`: a small neural network; line width is the size of a weight, colour its sign.

SVGs measure their container (`useWidth`) and draw at true pixel width, so text stays readable on phones. `fitHeight` gives each picture a height that leaves room for the note and the controls. `Stage` arranges one, two or three pictures and always sits on its own lit surface (`--stage-1`, `--stage-2`, `--panel`, `--plot`), clearly apart from the page.

Classes use both a colour and a shape. The interface colours are defined once at the top of `styles/app.css`.

## 5. Lessons

Each topic has two files:

- `src/content/lessons/M0xx.md`: ten fixed headings and a quiz (`?` question, `-` wrong, `*` right, `>` explanation). `lessons.ts` reads it and `components/Markdown.tsx` draws it.
- `src/content/python/M0xx.py`: the script. Lines after `# --- checks` assert the numbers quoted in the text and are not shown.

`scripts/run_lessons.py` runs every script and stores what it prints in `src/content/outputs.json`. With `--check` it fails if any output changed.

## 6. Progress and reviews (src/store.ts)

`progress` holds the four mastery ticks, `study` what the app noticed (read, watched, best quiz, review level and date), `activity` the steps per day. `nextReview` moves a topic through 1, 3, 7, 21 and 60 days. Answering early improves the score but does not skip a level; a weak quiz goes back to the first level. `restore` merges a backup so that work from either side is kept.

## 7. Adding a visualizer

1. Write an `Algo` in the right `src/engine/algorithms/*.ts` file and export it; the registry picks it up.
2. List the topic codes it teaches in `topics`, the main one first, and describe it in `src/content/families.ts`. If another visualizer lists a topic at the same position, name the first choice in `PRIMARY` (`registry.ts`).
3. Record frames with `rec.f(() => ({ line, note, vars, row, panels }))`. Keep `row.length === columns.length`.
4. Add presets (seeded generators) and a `complexity` block. Use `sizes: []` when a benchmark would be meaningless.
5. If a Python library has the same algorithm, add it to `tests/reference/generate.py` and `tests/reference.test.ts`. If not, test a property that must hold in `tests/theory.test.ts`.
6. If it becomes the first visualizer of a topic, check that topic in `src/content/showcase.ts` and refresh the coverage table with `npx vitest run tests/showcase.test.tsx -u`.
7. Run `npm run check`.

## 8. Quality guards

| Guard | Where |
|---|---|
| Same answers as scikit-learn, SciPy, statsmodels, pandas and XGBoost on shared data | `tests/reference.test.ts` |
| Mathematical properties: gradients, decompositions, coverage, optimality | `tests/theory.test.ts` |
| Fixed bugs stay fixed; review dates, streaks and backups | `tests/behaviour.test.ts` |
| Default traces stay under 500 KB and 1 s; no crash, hang, NaN or infinity on difficult input | `tests/robustness.test.ts` |
| Every page, lesson and picture renders | `tests/render.test.tsx` |
| 85 honest tour entries, exact steps, cache bound, tour order, reduced motion, failed runs, queue against latest wins, coverage table up to date | `tests/showcase.test.tsx` |
| 85 complete lessons, valid formulas, one right answer per question, saved output for each script | `tests/content.test.ts` |
| A broken picture shows a message instead of breaking the page | `PanelBoundary` in `viz/Panels.tsx` |

## 9. Delivery workflow

```
feature branch → PR → GitHub Actions (npm ci, audit, lint, test, build)
             → merge to main → same checks → is Pages on? → upload dist → deploy to GitHub Pages
```

`vite.config.ts` uses `base: './'` and the router uses hash URLs, so the built site works under any path.

## 10. Known limits

- Visualizers favour small, readable inputs: up to 400 points, 600 values, 60 table rows. Larger datasets belong on the Experiments page.
- 51 of the 84 visualizers are compared with a reference library. The others are covered by the theory and robustness tests.
- Python does not run inside the app. Lessons show saved output; the notebooks run in Jupyter or Colab.
- Progress lives in `localStorage`, so it is per browser. Backup and restore move it by hand.
- The engine is loaded twice, on the page (for names and settings) and in the worker (to compute).
- The drawing pad needs a pointer. Pasting CSV is the keyboard route to the same data.
