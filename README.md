# ML Visualized

[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Step through 85 machine-learning topics the way Python Tutor steps through code. Every topic opens a page where you can:

- **Visualize**: the algorithm's code runs line by line. A gold arrow shows the current line, the variables panel shows what changed, the canvas redraws, and a step table records the intermediate values.
- **Read the summary**: intuition → why it exists → how it works → example → maths → Python syntax → what to watch out for → a practice task.
- **See the complexity**: Big-O time and space, plus a live benchmark that times the real algorithm in your browser and compares it with the theoretical curve.
- **Solve your own problem**: click points onto a canvas or paste CSV, tables, baskets, ratings or a grid world. The same algorithm then solves *your* data step by step.
- **Share and export**: copy a link that reopens a visualiser with the same settings and the same sample, and download any step table as CSV.

The home screen is a chess board. The 8 modules are the 8 files (a–h), and each topic is a square. Squares fill in as you complete the 4-step finish-a-topic checklist, and a ♞ marks where you left off. Progress is saved in your browser, and you can back it up to a file and restore it somewhere else.

The **Problem Lab** reads the shape of pasted numbers (one column, x/y, or x/y/class). It suggests the kinds of problem the data fits, then opens the right visualiser with your data loaded.

Your data can be on any scale. Exam marks out of 100 or prices in thousands are standardised where the algorithm needs it (and the page says so), and sliders such as DBSCAN's `eps` or a query point move to fit your numbers.

## Screenshots

### The board

![Chess-board home screen with all 85 topics in 8 module files](docs/screenshots/board.png)

### Step-by-step visualiser

![K-means running line by line with its code, variables, plot and step table](docs/screenshots/visualiser.png)

![Support vector machine after converging, with its decision regions and margin](docs/screenshots/svm.png)

### Topic summary and Problem Lab

![K-means summary with the finish-this-square checklist](docs/screenshots/summary.png)

![Problem Lab reading pasted data and suggesting classifiers](docs/screenshots/lab.png)

### On a phone

<img src="docs/screenshots/mobile.png" alt="The board on a phone screen" width="320">

## Coverage

| | |
|---|---|
| Topics with a summary | 85 / 85 (M001–M085) |
| Step-by-step visualisers | 58, covering all 85 topics (some visualisers serve several related topics) |
| Visualisers with a scaling benchmark | 28 |
| Automated tests | 308: reference checks against scikit-learn, SciPy and pandas, every preset of every visualiser, edge cases (tiny data, duplicates, one class, huge numbers, max settings), performance budgets, every page rendering, content integrity, parsers |

### How the numbers are checked

`tests/reference/generate.py` builds small datasets and saves what scikit-learn, SciPy and pandas answer. The test suite then runs the visualisers on the same data and compares: OLS, regression trees, gradient boosting, KNN, Gaussian and multinomial naive Bayes, decision trees, logistic regression, AdaBoost, SVM, ROC-AUC, k-means, silhouette, DBSCAN, all four linkages, PCA, Apriori, IQR fences, `describe()`, KNN imputation and NDCG.

That is 22 of the 58 visualisers. The others are covered by the general tests, not by a reference library.

### Simplified versions

Some topics are taught with **simplified from-scratch versions**, not the real libraries:

- XGBoost and LightGBM are shown through the GBDT visualiser with an XGBoost-style leaf penalty λ.
- SHAP is shown as exact Shapley values on a 3-feature model.
- MLflow is shown through a reproducibility-with-seeds demo.

Each summary gives the real library syntax.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Build | Vite 8 + TypeScript 7 | Fast dev server, typed code, static output |
| UI | React 19 + React Router 7 (hash routes) | Component model; hash routes work on GitHub Pages without server config |
| Engine | Plain TypeScript in **Web Workers** | Algorithms never block the UI; a watchdog kills and restarts runs that take more than 8 s; benchmarks get their own worker |
| Drawing | Hand-written SVG + `d3-scale` | Full control over the scene; no heavy chart library |
| Maths | KaTeX | Proper formula rendering |
| State | Zustand + `localStorage` | Progress, settings and your data are saved in the browser |
| Tests and lint | Vitest + Oxlint | Tests run the same engine code the browser runs |
| CI/CD | GitHub Actions → GitHub Pages | Every push to `main` is audited, linted, tested and built, then deployed if Pages is switched on |

## Architecture

```
            ┌──────────────────────────── main thread ───────────────────────────┐
 Board ──►  │ TopicPage ── useRun(algo, data, params) ──► engine client (Promise) │
 Lab   ──►  │   │  Visualize: CodePanel · VarsPanel · Player · PanelView · Table   │
            │   │  Summary · Complexity · DataEditor (your problem)                │
            └───┼───────────────────────────────────────▲──────────────────────────┘
                │ postMessage {run | bench}             │ Trace {frames, result}
            ┌───▼──────────────────── Web Worker ───────┴──────────────────────────┐
            │ registry.runAlgo(id, data, params)                                   │
            │   algo.run(data, params, rec)  ──►  rec.f(() => Frame) …             │
            │   Frame = { line, note, vars, row, panels: [plane | tree | heat |    │
            │             grid | bars | dendro | table] }                          │
            └──────────────────────────────────────────────────────────────────────┘
```

The key idea: **algorithms emit scenes, not pixels.** Each visualiser is a pure function. It records frames that describe *what* to show (points, lines, regions, a tree, a heatmap). Seven generic renderers know *how* to draw them, so adding a topic means writing one tracer and no UI code.

More detail, including the data flow, how a run stays responsive, and how to add a visualiser, is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Release notes are in [CHANGELOG.md](CHANGELOG.md).

## Run it locally

```bash
npm install
npm run dev        # http://localhost:5173
npm test           # 308 tests
npm run lint       # static checks
npm run build      # typecheck + production build into dist/
npm run check      # lint, tests and build in one go
```

Requires Node 20.19+ (22 recommended).

## Put it online

1. Open **Settings → Pages** in the GitHub repository and set **Source** to **GitHub Actions**.
2. Run the *Test, build and deploy* workflow again (or push to `main`).

Until Pages is switched on, the workflow still runs every check and skips only the deploy step. The site is static: no server, database or API keys.

## Project layout

```
src/
  engine/            pure algorithm code (no React)
    types.ts         Frame, Panel, Trace, Algo contracts
    math.ts          seeded RNG, linear algebra helpers
    datasets.ts      seeded synthetic datasets
    models.ts        shared learners (logistic, CART trees, KNN) and feature scaling
    algorithms/      58 tracers grouped by module
    registry.ts      list of visualisers, runAlgo, benchAlgo, settings that fit the data
  worker/            Web Worker + Promise client with timeouts
  viz/               SVG renderers for each panel kind
  player/            playback, code, variables and step-table panels
  components/        data editor, point pad, parsers
  content/topics.ts  the 85 topic summaries
  pages/             Board, TopicPage, Lab
tests/               engine, behaviour, reference, render, content and parser tests
  reference/         answers from scikit-learn, SciPy and pandas, and the script that makes them
```

## License

Original project code is available under the [MIT License](LICENSE). Third-party dependencies retain their own licenses.
