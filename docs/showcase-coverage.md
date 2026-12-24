# Concept tours: coverage of all 85 topics

Generated from `topics.ts`, `registry.ts` and `showcase.ts` by `tests/showcase.test.tsx`, which fails when this file is out of date. To refresh it: `npx vitest run tests/showcase.test.tsx -u`.

- **ready**: the default run of the primary visualizer teaches the topic as it is.
- **framed**: another example, other settings, other steps or another visualizer of the topic. The reason is given below.
- **built**: a visualizer was written or extended for this topic.

| Module | Topics | Ready | Framed | Built |
|---|---|---|---|---|
| M01 Foundations and framing | 12 | 6 | 2 | 4 |
| M02 Data preparation | 12 | 11 | 1 | 0 |
| M03 Regression | 12 | 7 | 2 | 3 |
| M04 Classification | 12 | 12 | 0 | 0 |
| M05 Ensembles and tuning | 8 | 7 | 1 | 0 |
| M06 Unsupervised | 9 | 7 | 2 | 0 |
| M07 Evaluation and reliability | 10 | 5 | 2 | 3 |
| M08 Advanced | 10 | 10 | 0 | 0 |
| **All** | **85** | **65** | **10** | **10** |

Topics: 12 + 12 + 12 + 12 + 8 + 9 + 10 + 10 = 85. Ready: 6 + 11 + 7 + 12 + 7 + 7 + 5 + 10 = 65. Framed: 2 + 1 + 2 + 0 + 1 + 2 + 2 + 0 = 10. Built: 4 + 0 + 3 + 0 + 0 + 0 + 3 + 0 = 10. Together 65 + 10 + 10 = 85.

Steps are given as played / recorded. Every run uses seed 7.

## M01 Foundations and framing

| Topic | Visualizer | Also | Example | Settings changed | Steps | Pictures | Status |
|---|---|---|---|---|---|---|---|
| M001 AI vs ML vs DL | `venn` | `mlp` | v | - | 4 / 4 | plane | ready |
| M002 Learning paradigms | `paradigms` | `labelprop`, `qlearn` | m | - | 5 / 5 | plane | ready |
| M003 Supervised learning | `supervised` | `ols`, `logreg` | two | - | 8 / 8 | plane | built |
| M004 Unsupervised learning | `unsup` | `kmeans`, `labelprop` | mix | - | 6 / 6 | plane | built |
| M005 Semi-supervised learning | `labelprop` | - | moons | - | 24 / 26 | plane | ready |
| M006 Self-supervised learning | `masked` | - | s | - | 3 / 3 | plane, bars | ready |
| M007 Reinforcement learning | `qlearn` | `valueiter` | g | - | 21 / 45 | grid | framed |
| M008 Regression vs classification | `regcls` | `ols`, `logreg` | m | - | 6 / 6 | plane | built |
| M009 Features, labels, samples | `shapes` | `ols` | s | - | 6 / 6 | table | ready |
| M010 Parameters vs hyperparameters | `knobs` | `ols` | wave | - | 13 / 13 | plane, bars | built |
| M011 Train / validation / test | `split` | `biasvar` | imb | - | 7 / 7 | plane | ready |
| M012 Generalization, bias, variance | `bvd` | `biasvar`, `lcurve` | w | - | 11 / 11 | plane | framed |

- **M003**: New visualizer. The topic used to borrow the straight-line fit, which never shows new, unanswered questions.
- **M004**: New visualizer. The topic used to borrow k-means, which shows groups but no directions or rare points.
- **M007**: Value iteration already knows the map, so it cannot show learning by trial and error. The tour plays the first and the last episode of Q-learning instead.
- **M008**: New visualizer. The topic used to borrow the straight-line fit, which shows only the regression half.
- **M010**: New visualizer. The topic used to borrow the straight-line fit, which has no knob that you would tune.
- **M012**: It measures bias and variance directly. The polynomial fit, first in the registry, is shown under M027.

## M02 Data preparation

| Topic | Visualizer | Also | Example | Settings changed | Steps | Pictures | Status |
|---|---|---|---|---|---|---|---|
| M013 Problem definition | `framing` | - | s | - | 22 / 22 | bars, plane | ready |
| M014 Dataset collection | `sampling` | - | c | - | 11 / 11 | bars, plane | ready |
| M015 Exploratory data analysis | `eda` | - | people | - | 6 / 6 | table, bars | ready |
| M016 Missing-data mechanisms | `mechanisms` | `eda` | s | - | 5 / 5 | plane, bars | ready |
| M017 Missing-value imputation | `impute` | - | people | - | 5 / 5 | table | ready |
| M018 Categorical encoding | `encoding` | `catts` | c | cities = Salem, Erode, Chennai, Salem, Chennai, Erode | 8 / 8 | table | framed |
| M019 Scaling and normalization | `scaling` | - | skew | - | 3 / 3 | plane | ready |
| M020 Outlier detection | `iqr` | `iforest` | v | - | 7 / 7 | plane | ready |
| M021 Feature engineering | `feateng` | `kernelLift` | h | - | 5 / 5 | plane | ready |
| M022 Feature selection | `selectk` | - | f | - | 9 / 9 | bars | ready |
| M023 Data leakage | `leakage` | - | noise | - | 3 / 3 | bars | ready |
| M024 Splitting and cross-validation | `kfold` | - | o | - | 6 / 6 | heat | ready |

- **M018**: The standard example has four cities and eight rows, too wide to read in a small panel. Six rows with three cities show the same step.

## M03 Regression

| Topic | Visualizer | Also | Example | Settings changed | Steps | Pictures | Status |
|---|---|---|---|---|---|---|---|
| M025 Ordinary least squares | `ols` | - | line | - | 45 / 46 | plane | framed |
| M026 Linear regression assumptions | `assumptions` | `ols` | ok | - | 5 / 5 | plane | ready |
| M027 Polynomial regression | `biasvar` | - | wave | - | 12 / 12 | plane | built |
| M028 Ridge regression (L2) | `regpath` | - | six | penalty = ridge | 23 / 23 | bars | framed |
| M029 Lasso regression (L1) | `regpath` | - | six | - | 23 / 23 | bars | ready |
| M030 Elastic Net | `regpath` | - | six | penalty = enet | 12 / 23 | bars | built |
| M031 Robust regression | `huber` | - | out | - | 21 / 21 | plane | ready |
| M032 Decision-tree regression | `treereg` | - | wave | - | 7 / 7 | plane | ready |
| M033 Random-forest regression | `forestreg` | - | wave | - | 12 / 12 | plane | ready |
| M034 Gradient-boosted regression trees | `gbrt` | - | wave | - | 30 / 31 | plane | ready |
| M035 Quantile regression | `gbrt` | - | wave | loss = quantile, alpha = 0.9 | 29 / 31 | plane | built |
| M036 Multioutput regression | `multiout` | - | m | - | 5 / 5 | plane, bars | ready |

- **M025**: The last step checks the residuals, which is the topic of M026. This tour ends with the finished line.
- **M027**: Extended. The verdict per degree now follows the measured errors; it used to call degree 2 flexible enough although it fits no better than a line.
- **M028**: The visualizer opens with lasso; this topic needs the L2 penalty.
- **M030**: Extended. The notes now say what the L1 part and the L2 part each do to the twin features x1 and x4. The visualizer opens with lasso; this topic needs both penalties. The steps stop while the penalty is strong enough to show sparse and shared weights at once.
- **M035**: Extended. Each step now reports the share of points on or below the curve. The visualizer opens with squared error, which predicts the mean; this topic needs the quantile loss.

## M04 Classification

| Topic | Visualizer | Also | Example | Settings changed | Steps | Pictures | Status |
|---|---|---|---|---|---|---|---|
| M037 Binary and multiclass classification | `ovr` | `logreg`, `softmax` | b3 | - | 5 / 5 | plane | ready |
| M038 Logistic regression | `logreg` | - | overlap | - | 51 / 56 | plane | ready |
| M039 Softmax / multinomial logistic | `softmax` | - | b3 | - | 25 / 53 | plane | ready |
| M040 K-nearest neighbors | `knn` | - | b3 | - | 13 / 13 | plane | ready |
| M041 Gaussian Naive Bayes | `gnb` | - | b2 | - | 3 / 3 | plane | ready |
| M042 Multinomial Naive Bayes | `mnb` | - | spam | - | 8 / 8 | heat, bars | ready |
| M043 Decision-tree classification | `dtree` | - | b3 | - | 5 / 5 | plane | ready |
| M044 Random-forest classification | `rforest` | - | moons | - | 11 / 11 | plane | ready |
| M045 Support vector machines | `svm` | - | sep | - | 30 / 30 | plane | ready |
| M046 Kernel methods | `kernelLift` | `svm` | rings | - | 4 / 4 | plane | ready |
| M047 Class imbalance and resampling | `imbalance` | - | imb | - | 13 / 13 | plane | ready |
| M048 Probability calibration | `calibration` | - | over | - | 3 / 3 | plane | ready |

## M05 Ensembles and tuning

| Topic | Visualizer | Also | Example | Settings changed | Steps | Pictures | Status |
|---|---|---|---|---|---|---|---|
| M049 Bagging | `rforest` | `forestreg` | moons | maxf = 2 | 11 / 11 | plane | framed |
| M050 Boosting intuition | `adaboost` | - | moons | - | 12 / 12 | plane | ready |
| M051 Gradient boosting (GBDT) | `gbclf` | `gbrt` | moons | - | 15 / 15 | plane | ready |
| M052 XGBoost | `xgb` | - | wave | - | 15 / 15 | plane | ready |
| M053 LightGBM / CatBoost | `lgbm` | `catts` | step | - | 9 / 9 | plane, bars | ready |
| M054 Grid and random search | `gridsearch` | - | moons | - | 24 / 31 | heat | ready |
| M055 Bayesian optimization | `bayesopt` | - | f | - | 9 / 9 | plane | ready |
| M056 Pipelines | `pipeline` | - | s | - | 8 / 8 | table, bars | ready |

- **M049**: Every split may use both features, which turns the random forest into plain bagging. The regression forest, first in the registry, is shown under M033.

## M06 Unsupervised

| Topic | Visualizer | Also | Example | Settings changed | Steps | Pictures | Status |
|---|---|---|---|---|---|---|---|
| M057 K-means clustering | `kmeans` | `elbow` | blobs3 | - | 25 / 27 | plane | ready |
| M058 Hierarchical clustering | `hierarchical` | - | small | - | 25 / 25 | plane, dendro | ready |
| M059 DBSCAN / density clustering | `dbscan` | - | blobs | eps = 0.8 | 34 / 62 | plane | framed |
| M060 Cluster evaluation | `silhouette` | `elbow` | blobs | - | 24 / 26 | plane, bars | ready |
| M061 Principal component analysis | `pca` | - | corr | - | 13 / 13 | plane | ready |
| M062 Singular value decomposition | `svd` | - | i | rank = 3 | 5 / 5 | heat, bars | framed |
| M063 Isolation forest | `iforest` | - | blob | - | 13 / 13 | plane | ready |
| M064 Association rules | `apriori` | - | groceries | - | 4 / 4 | table | ready |
| M065 Matrix factorization | `matfact` | `reckit` | ratings | - | 28 / 28 | heat | ready |

- **M059**: The default example has no noise points at all, so it cannot show half of the idea. With eps 0.8 this one has three dense groups and scattered noise.
- **M062**: With all six layers the copy is perfect but needs more numbers than the original. Three layers show what a low-rank copy is for.

## M07 Evaluation and reliability

| Topic | Visualizer | Also | Example | Settings changed | Steps | Pictures | Status |
|---|---|---|---|---|---|---|---|
| M066 Regression metrics | `regmetrics` | - | line | - | 15 / 15 | plane, bars | ready |
| M067 Classification metrics | `confusion` | `imbalance` | ov | - | 4 / 21 | heat, bars | framed |
| M068 Confusion matrix | `confusion` | - | ov | - | 18 / 21 | plane, heat | built |
| M069 ROC-AUC and PR curves | `roc` | - | ov | - | 26 / 37 | plane | ready |
| M070 Stratification | `split` | `kfold` | imb | stratify = both | 11 / 11 | plane, bars | built |
| M071 Time-aware validation | `kfold` | `forecast` | o | scheme = time | 6 / 6 | heat | framed |
| M072 Learning curves | `lcurve` | - | moons | - | 11 / 11 | plane | ready |
| M073 Feature importance and permutation | `permimp` | - | f | - | 6 / 6 | bars | ready |
| M074 SHAP and LIME basics | `shapley` | `lime` | m | - | 13 / 13 | bars | ready |
| M075 Experiment tracking and reproducibility | `tracking` | `seeds` | k | - | 8 / 8 | plane, table | built |

- **M067**: Shares its run with the confusion matrix (M068). This tour plays the steps that turn the four counts into precision, recall and F1.
- **M068**: Extended. After 16 single points a new step counts the rest, so the table no longer jumps. Shares its run with the classification metrics (M067). This tour stops when the last point has been counted.
- **M070**: Extended. The split visualizer has a new choice, "Compare both". A stratified split alone does not show what it prevents, so the tour cuts the same rows at random first.
- **M071**: The forecasting run, first in the registry, has a single split and is shown under M076. This one shows every fold ending before its validation rows start.
- **M075**: New visualizer. The topic used to show random seeds only, without any record of a run.

## M08 Advanced

| Topic | Visualizer | Also | Example | Settings changed | Steps | Pictures | Status |
|---|---|---|---|---|---|---|---|
| M076 Time-series forecasting | `forecast` | - | season | - | 14 / 14 | plane | ready |
| M077 Recommender evaluation | `reckit` | - | m | - | 6 / 6 | table, bars | ready |
| M078 Concept drift | `cdrift` | `drift` | s | - | 16 / 16 | plane | ready |
| M079 Active learning | `active` | - | moons | - | 16 / 16 | plane | ready |
| M080 Adaptive learning / knowledge tracing | `bkt` | - | a | - | 10 / 10 | plane | ready |
| M081 Markov decision processes | `valueiter` | - | g | - | 22 / 22 | grid | ready |
| M082 Q-learning | `qlearn` | - | g | - | 24 / 45 | grid | ready |
| M083 Causal inference | `causal` | - | c | - | 4 / 4 | bars | ready |
| M084 Uncertainty and calibration | `conformal` | `uncert`, `calibration` | line | - | 3 / 3 | plane | ready |
| M085 Fairness and responsible ML | `fairness` | - | f | - | 3 / 3 | plane, bars | ready |
