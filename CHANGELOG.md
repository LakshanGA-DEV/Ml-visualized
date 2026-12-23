# Changelog

## 1.2.0: correct numbers, any scale

The visualisers are now compared with scikit-learn, SciPy and pandas on the same data. That comparison and a full read of the engine found the bugs below.

**Fixed: wrong results**
- AdaBoost ignored its own sample weights when choosing a split, so later stumps were not the best ones.
- Stratified cross-validation only knew classes 0 and 1: with three classes the third always landed in the first fold, and "positives" could read 153%. Cross-validation, grid search and AdaBoost now handle up to five classes, and two-class methods say which class is positive.
- Gradient descent failed on large feature values: logistic regression scored 53% on exam-mark data where the correct answer is 90%, and linear regression diverged at every learning rate. Such features are now standardised first and results are shown in the original units.
- ROC-AUC depended on the order of points with equal scores.
- k-means++ took x from one point and y from another for its first centre.
- KNN imputation treated rows with more gaps as more similar, unlike `KNNImputer`.
- `describe()` used the population standard deviation; pandas uses the sample one.
- The spam filter scored words it had never seen; `CountVectorizer` drops them.
- Forecasts on short series reported an error over a negative number of steps.
- Recall@k and NDCG could exceed 1 with repeated items. Knowledge tracing counted a trailing comma as a wrong answer.
- Permutation importance and calibration were scored on their own training rows.
- The class-imbalance demo made up positive points when there were too few.

**Fixed: teaching and interface**
- The default DBSCAN demo now shows two moons as two clusters (it showed three).
- The SVM plot shades the margin differently, as its legend always claimed.
- The Lasso path no longer describes L2 behaviour.
- Board squares line up in rows across all eight files.
- Summary pages with long formulas or code no longer scroll sideways on phones.
- Player shortcuts no longer block Cmd/Alt + arrow browser navigation, and arrow keys on the tabs no longer move the player.
- New pages open at the top, and the page title resets on the board and in the lab.
- The drawing pad refits when you paste points that fall outside its frame.

**Added**
- Sliders for `eps`, query points and row index follow the scale of your data.
- Back up progress to a file and restore it in another browser.
- Shared links also carry the example and the sample.
- Step table rows work with the keyboard; screen readers are no longer flooded during playback.
- `npm run lint` and `npm run check`. The workflow also runs lint and a dependency audit.

**Changed**
- React 19, React Router 7 (fixes four security advisories), Vite 8.4 and TypeScript 7.1. The main script grew from 81 kB to 109 kB gzipped as a result.
- Decision regions are drawn with merged rectangles instead of one per cell.
- The workflow no longer fails when GitHub Pages is off: it explains how to switch it on and skips the deploy.
- Unused helpers, types and CSS variables removed.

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

## 1.0.0

- First release: chess-board home, 58 step-by-step visualisers covering all 85 topics, summaries, complexity benchmarks, your-own-data editor, Problem Lab, CI/CD to GitHub Pages.
