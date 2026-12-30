# ML Visualizer

[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**[Live demo](https://ml-visualized-spartanz8.vercel.app/)**: runs in your browser, nothing to install. [Screenshots](docs/screenshots)

**See, play and understand machine learning.** 85 lessons, 84 step-by-step visualizers, animated tours of every topic and a lab for fair model comparisons, all in the browser. No server, no account, no upload.

![Home screen with the menu, the 3D decision boundary and the concept cards](docs/screenshots/home.png)

## Landing page

Open `/landing.html` in the app or the live demo. Everything on it moves and can be tried out.

![ML Visualizer landing page](docs/screenshots/landing-page.webp)

<details>
<summary>On a phone</summary>

<img src="docs/screenshots/landing-page-phone.webp" alt="ML Visualizer landing page on a phone" width="300">

</details>

## What is inside

| Page | What you do there |
|---|---|
| **Learn** | 85 lessons in 8 modules (M001–M085). Each has the intuition, why it exists, how it works, a worked example with every number, the maths, Python with its real output, common mistakes, practice tasks and a quiz. |
| **Visualizer** | Watch an algorithm run line by line. The gold arrow shows the current line, the variables show what changed, and the picture redraws at every step. Change any setting and it runs again. |
| **Concept tours** | All 85 topics as short animated panels, one tour per module (M01–M08). Press play and watch one idea after another, with the running code line, the step note and an honest note on what is simplified. Open them from Home, Learn, Algorithms or any lesson. |
| **Algorithms** | All 84 visualizers in 10 families, with a filter. |
| **Datasets** | Iris, wine, breast tumours, diabetes and nine teaching sets. Look at the numbers, send two columns to a visualizer, or add your own CSV. |
| **Experiments** | Compare up to eight models on the same folds with a baseline, spread per fold, confusion matrices and a saved log. |
| **Notebook** | Every script in one place, next to your notes. Download one lesson or all 85 as a Jupyter notebook. |
| **Progress tracker** | Mastered topics, quiz results, study streak, study calendar and a review plan. |

### A concept tour

![Tour of the classification module: twelve panels, the active one highlighted in gold, with the controls and the step note](docs/screenshots/tour.png)

![The code window of a tour with the current line, the variables, the result and the honest note](docs/screenshots/tour-code.png)

![Index of the eight module tours with a link to every topic](docs/screenshots/tours.png)

### The visualizer

![K-means running line by line with its code, variables and plot](docs/screenshots/visualizer.png)

![A neural network with its decision regions, weights and loss](docs/screenshots/network.png)

![XGBoost with the current tree, the loss and all settings](docs/screenshots/tree.png)

### A lesson

![Lesson on ordinary least squares with the progress panel](docs/screenshots/lesson.png)

![The Python script of a lesson with its real output](docs/screenshots/lesson-code.png)

### Data, experiments and progress

![Iris data with scatter plot and summary](docs/screenshots/datasets.png)

![Five models compared over the same five folds](docs/screenshots/experiments.png)

![Progress tracker with modules, study days and reviews](docs/screenshots/progress.png)

### On a phone

![Home, visualizer and lesson on a phone](docs/screenshots/phone.png)

![Concept tours, a playing panel and its code on a phone](docs/screenshots/tour-phone.png)

## How the concept tours work

- A tour plays the topics of a module in the order of the course and stops at the end, where it offers the next module.
- **Controls**: play and pause, previous and next topic, restart, five speeds. Click a panel to jump to it. On the keyboard, Space plays and pauses, and the arrow keys go step by step.
- Every picture, number and code line comes from a real run of the visualizer behind it, always with the same example and seed. Your own settings and data are not used, and nothing is marked as watched.
- A link can point at one topic: `#/showcase/M06?topic=M059`.
- If your system asks for reduced motion, nothing plays by itself. The panels show their final picture and you step by hand.
- Which visualizer, example and settings each topic uses, and why, is listed in [docs/showcase-coverage.md](docs/showcase-coverage.md).

## How the progress tracker works

- Reading a lesson, watching a visualizer to the last step and passing the quiz are recorded by themselves.
- A topic is **mastered** when you tick its four steps: explain it, work an exercise, apply it, revisit it.
- After a quiz the topic comes back for review after 1, 3, 7, 21 and 60 days. A weak quiz sends it back to the first level. The bell shows what is due.
- Everything is stored in your browser. **Save a backup** writes a file that you can restore on another device; newer work is never lost when you merge.

## How the numbers are checked

| Check | Where |
|---|---|
| 51 of the 84 visualizers give the same answers as scikit-learn, SciPy, statsmodels, pandas or XGBoost on the same data (CatBoost: its published formula) | `tests/reference.test.ts` |
| The cross-validated scores of the Experiments page match scikit-learn fold by fold on iris, breast tumours and diabetes | `tests/reference.test.ts` |
| Backpropagation matches numerical gradients, bias² + variance + noise adds up, conformal intervals reach their coverage, Q-learning agrees with value iteration, and more | `tests/theory.test.ts` |
| Every visualizer survives tiny, repeated, one-class and huge inputs and every extreme setting | `tests/robustness.test.ts` |
| Every lesson is complete, every formula renders, every question has exactly one right answer | `tests/content.test.ts` |
| Every one of the 85 tour entries is complete and points at a real example; panels show exactly what the engine computed; the tour keeps its order, and its queue never cancels a visualizer run | `tests/showcase.test.tsx` |
| Every script really ran. Its printed output is what the lesson shows, and the numbers in the worked examples are asserted | `scripts/run_lessons.py` |

1187 automated tests run on every push.

### What is simplified

The algorithms are written from scratch in TypeScript so that each step can be shown.

- The LightGBM and XGBoost visualizers use one feature and small trees. The split and leaf formulas are the real ones.
- CatBoost is shown through its ordered target encoding only.
- SHAP is computed exactly over all orders on a three-feature model.
- The neural network has one hidden layer and trains with full-batch gradient descent.

Each lesson also gives the library call in one line, where a library has one.

## Run it locally

```bash
npm install
npm run dev        # http://localhost:5173
npm run check      # lint, tests, typecheck and build
```

Requires Node 20.19+ (24 recommended).

To run the lesson scripts yourself or refresh their saved output:

```bash
pip install -r scripts/requirements.txt
python scripts/run_lessons.py --check    # fails if any output changed
python scripts/run_lessons.py            # rewrites src/content/outputs.json
```

## Put it online

1. Open **Settings → Pages** in the GitHub repository and set **Source** to **GitHub Actions**.
2. Run the *Test, build and deploy* workflow again (or push to `main`).

Until Pages is switched on, the workflow runs every check and skips only the deploy step. The site is static: no server, database or API keys.

## How it is built

```
            ┌──────────────────────────── main thread ───────────────────────────┐
 pages ──►  │ useRun(algo, data, settings) ──► engine client: latest run wins    │
 tours ──►  │ SegmentCache(topic) ───────────► engine client: queue, one by one  │
            │ Stage: note · panels · player     Code · Variables · Step table    │
            └───┬───────────────────────────────────────▲────────────────────────┘
                │ postMessage {run | bench | experiment} │ Trace {frames, result}
            ┌───▼──────────────────── Web Worker ───────┴────────────────────────┐
            │ registry.runAlgo(id, data, settings)                               │
            │   algo.run(data, settings, rec)  ──►  rec.f(() => Frame) …         │
            │   Frame = { line, note, vars, row, panels: [plane | tree | net |   │
            │             heat | grid | bars | dendro | table] }                 │
            └────────────────────────────────────────────────────────────────────┘
```

**Algorithms emit scenes, not pixels.** Each visualizer is a pure function that records frames describing *what* to show. Eight generic renderers know *how* to draw them, so a new visualizer needs no UI code. More in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Release notes are in [CHANGELOG.md](CHANGELOG.md).

| Layer | Choice |
|---|---|
| Build | Vite 8, TypeScript 7 |
| UI | React 19, React Router 7 (hash routes, so any static host works), Zustand |
| Engine | Plain TypeScript in Web Workers with a watchdog |
| Drawing | Hand-written SVG and canvas, `d3-scale`, KaTeX for formulas |
| Tests | Vitest, Oxlint, reference data from Python |
| CI/CD | GitHub Actions → GitHub Pages |

```
src/
  content/           topics.ts, lessons/M001.md …, python/M001.py …, saved outputs, datasets
  engine/            pure algorithm code: models, datasets, experiments, registry
    algorithms/      84 visualizers grouped by module
  worker/            Web Worker and its client
  viz/               the stage and the renderers
  player/            playback, code, variables and step table
  showcase/          concept tours: which steps to play, their cache and their clock
  components/        lesson text, quiz, data editor, drawing pad
  pages/             one file per page
  ui/                menu, search, commands, icons, home scene
scripts/             runs all lesson scripts and saves their output
tests/               the checks listed above; reference/ holds the Python side
```

## Data sources

- **Iris** (R. A. Fisher), **Wine** and **Breast Cancer Wisconsin (Diagnostic)**: UCI Machine Learning Repository, CC BY 4.0.
- **Diabetes**: Efron, Hastie, Johnstone and Tibshirani (2004), *Least Angle Regression*, as shipped with scikit-learn.
- The breast tumour table uses the ten "mean" features. All other data is generated in the app with fixed seeds.

This is a study tool. Nothing in it is medical, legal or financial advice.

## License

The code and the lessons are available under the [MIT License](LICENSE). Datasets and third-party packages keep their own licenses.
