# Changelog

## 1.1.0: quality and performance pass

**Fixed**
- 17 crashes or invalid outputs (NaN/∞) found by stress-testing all 58 visualisers with awkward inputs: silhouette and PCA on identical points, R² on a constant target, ROC/confusion/logistic/SVM with class labels other than 0/1, active learning with one class, ranking metrics with an empty list.
- On phones, playback no longer scrolls the page to the code panel on every step.
- On phones, the visualiser picker for topics with two visualisers was hidden off-screen in the tab row; it now has its own row.
- Switching from your own data to a preset no longer deletes your data; it stays in the Data menu.
- Muted text now meets WCAG AA contrast (4.5:1) on every surface, including light board squares.

**Faster**
- Topic page chunk: 289 kB → 34 kB. KaTeX now loads only when a summary is opened.
- Main CSS: 58 kB → 30 kB, for the same reason.
- Traces are about 24% smaller (4.4 MB → 3.3 MB across all default runs; the largest drops from 845 kB to under 500 kB) because drawing coordinates are rounded.
- "Latest wins" scheduling: dragging a slider runs only the newest settings instead of queueing every intermediate value.
- Benchmarks run in their own worker and never delay the visualiser.
- Topic page code is prefetched when you hover or focus a board square.

**Added**
- Copy a link that reopens a visualiser with the same settings.
- Download any step table as CSV.
- "Forget my data" button.
- Remembered playback speed; when settings change while you are on the final step, the new run stays on its final step.
- Legend on heatmaps (for example, train vs validation folds).
- Arrow-key navigation between topic tabs, with proper tab/tabpanel roles.
- Search feedback on the board, including a message when nothing matches.
- A panel that fails to draw shows a message instead of breaking the page.
- 148 new tests (264 total): edge-case robustness, performance budgets, and server-side rendering of every page, summary and visualiser tab.
- "How this was built: AI-assisted, human-directed" section in the README.

## 1.0.0

- First release: chess-board home, 58 step-by-step visualisers covering all 85 topics, summaries, complexity benchmarks, your-own-data editor, Problem Lab, CI/CD to GitHub Pages.
