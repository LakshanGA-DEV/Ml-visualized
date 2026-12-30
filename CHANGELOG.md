# Changelog

## Unreleased

**Added**
- A landing page at `/landing.html`, linked from the menu as About.

## 2.1.0: concept tours for all 85 topics

**Added**
- **Concept tours** (`/showcase`): one animated tour per module. Each topic has a panel with a live run, one plain sentence and an honest note on what is simplified. The panels share one code window with the current line, the variables and the result.
- Tour controls: play, pause, previous, next, restart, five speeds, keyboard, links to a single topic. Reduced motion is respected.
- Links to the tours from Home, Learn, Algorithms, every lesson and the search.
- **5 more visualizers** (84 in total): supervised learning with new questions, unsupervised learning (groups, directions, rare points), regression against classification on the same data, parameters against hyperparameters, and an experiment log that repeats a run. All five are compared with scikit-learn.
- The split visualizer can compare a random and a stratified cut. Quantile boosting reports the share of points below its curve. Elastic net notes explain what each penalty does to twin features. The confusion matrix shows a step in which the remaining points are counted.
- `docs/showcase-coverage.md` lists the visualizer, example, settings and steps behind every panel.

**Fixed**
- The polynomial visualizer called degree 2 "flexible enough" although it fitted no better than a straight line, and missed overfitting when the error stayed high without rising. Its verdict now follows the measured errors.
- Which visualizer came first for a topic could differ between development and the built site. The lesson on LightGBM opened with CatBoost, for example. The order is now fixed.
- Heat maps and grid worlds have proper table rows for screen readers.
- Long bar labels are no longer cut off in dense charts.

**Changed**
- Pages scroll to the top only when you open another page, not when a page updates its own address.


## 2.0.0: ML Visualizer, a complete study app

The app has a new name, a new design and a full course inside.

**Added**
- **85 lessons**, one per topic: intuition, why it exists, how it works, a worked example with every number, the maths, a Python script with its real output, when to use it, common mistakes, practice, a summary and a three-question quiz.
- **22 more visualizers** (79 in total), so no topic borrows a picture from another one. New: neural network, XGBoost, LightGBM, CatBoost encoding, gradient boosting for classification, SVD, LIME, conformal prediction, concept drift, residual checks, one-vs-rest and one-vs-one, separate and chained outputs, bias and variance measured, choosing k, missing-data mechanisms, sampling bias, feature engineering, pipelines and more.
- **Progress tracker**: reading, watching and quizzes are recorded, with mastery steps, review dates after 1, 3, 7, 21 and 60 days, streak, study calendar, notes and backup.
- **Experiments**: up to eight models on the same folds, with a baseline, spread, warnings about overfitting and ties, decision regions, confusion matrices and a log you can export.
- **Datasets**: iris, wine, breast tumours, diabetes, nine teaching sets and your own CSV.
- **Notebook**: all scripts, your notes and Jupyter downloads.
- Search across lessons and visualizers, quick commands (Ctrl/Cmd + K), full screen.

**Fixed: accuracy**
- The SVM chose random pairs and could stop early. It now picks the most violating pair and reaches the exact optimum.
- Logistic and softmax regression report the true optimum next to gradient descent.
- Isolation forest used different trees for each point. All points now share one forest, and scores match scikit-learn.
- Label spreading used the wrong normalisation.
- Time-series folds start at the same rows as `TimeSeriesSplit`.
- The leakage demo called a covariance a correlation.
- The seeds demo stopped k-means after four rounds.
- Exponential smoothing starts from the first value; Gaussian naive Bayes smooths variances like scikit-learn; Huber regression estimates its scale around zero.
- Average precision was missing from the ROC page.
- Tree splits are found in O(d · n log n) instead of O(d · n²).

**Fixed: interface**
- The visualizer screen stands out from the page, and every picture, its controls, the code and the variables fit on one laptop screen.
- Wide tables of cells no longer run out of their frame, labels no longer overlap negative bars, and trees, networks and dendrograms use readable text sizes.

**Changed**
- The chess board, the topic page and the Problem Lab are replaced by the new pages. Old links and saved progress still work.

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
