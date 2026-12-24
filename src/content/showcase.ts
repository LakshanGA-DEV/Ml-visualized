// What the concept tours say about each of the 85 topics: a short label, one plain sentence and one honest note.
// Which visualizer a topic plays comes from the registry. Where that alone would not show the topic, an entry
// changes the visualizer, example, settings or steps, and `why` says so. tests/showcase.test.ts checks every line.
import type { Params } from '../engine/types'

export interface Tour {
  code: string
  label: string
  caption: string
  /** what the panel leaves out or simplifies */
  note: string
  /** another visualizer of this topic than the first one in the registry */
  algo?: string
  preset?: string
  params?: Params
  /** ranges of steps to play, like slice(from, to); all steps if missing */
  steps?: [number, number?][]
  /** needed as soon as algo, preset, params or steps are set */
  why?: string
  /** pictures to show, by their position in a step (default: the first) */
  show?: number[]
  /** shorter headings for the pictures, where the full ones do not fit into a panel */
  titles?: string[]
  /** the visualizer was written or extended so that this topic is shown honestly */
  built?: string
}
const T = (code: string, label: string, caption: string, note: string, more: Partial<Tour> = {}): Tour => ({ code, label, caption, note, ...more })

export const SHOWCASE: Tour[] = [
  // ---------------------------------------------------------------- M01 Foundations and framing
  T('M001', 'AI, ML and DL', 'Deep learning sits inside ML, and ML sits inside AI.', 'Three clean circles are a simplification. Many products mix hand-written rules with learned parts, and on small tables deep learning is rarely the best tool.'),
  T('M002', 'Learning paradigms', 'The feedback you have decides how a model can learn.', 'The five pictures are drawn to explain the idea; nothing is trained here. Real projects often combine several paradigms.'),
  T('M003', 'Supervised learning', 'Study with the answers, then face new questions.', 'Two made-up features with clean labels. With real labels the model also copies the mistakes and prejudice in the answers.', { built: 'New visualizer. The topic used to borrow the straight-line fit, which never shows new, unanswered questions.' }),
  T('M004', 'Unsupervised learning', 'No answers given: look for groups, directions and odd points.', 'K-means returns as many groups as you ask for, even in pure noise. Nothing here proves that the groups are real.', { built: 'New visualizer. The topic used to borrow k-means, which shows groups but no directions or rare points.' }),
  T('M005', 'Semi-supervised', 'A few labels spread along the shape of the data.', 'It works because the two moons barely touch. Where classes overlap, wrong labels spread just as confidently.'),
  T('M006', 'Self-supervised', 'Hide part of the data and learn to predict it.', 'A short made-up series stands in for text or images. A good score on the hidden values matters only if it helps the real task later.'),
  T('M007', 'Reinforcement learning', 'Try, collect a reward, do better next time.', 'A tiny grid with a simple reward. In real tasks a badly designed reward teaches the wrong behaviour, and trial and error can be costly.', { algo: 'qlearn', steps: [[0, 12], [36]], why: 'Value iteration already knows the map, so it cannot show learning by trial and error. The tour plays the first and the last episode of Q-learning instead.' }),
  T('M008', 'Regression or class', 'How much, or which one? The question picks the model.', 'The marks are made up. Turning a number into pass or fail throws detail away: 41 and 95 both become "pass".', { show: [0, 1], built: 'New visualizer. The topic used to borrow the straight-line fit, which shows only the regression half.' }),
  T('M009', 'Features and labels', 'One row is one sample; the last column is the answer.', 'Five invented students. Real tables also hold ID columns and gaps that must go before training.'),
  T('M010', 'Hyperparameters', 'You set the knob; training finds the weights.', 'Only alpha changes, and only six values are tried. The winner was picked on validation rows, so its score is slightly too good.', { show: [0, 1], titles: ['Fitted curve', 'Weights'], built: 'New visualizer. The topic used to borrow the straight-line fit, which has no knob that you would tune.' }),
  T('M011', 'Train, validation, test', 'Learn on one part, choose on another, test once.', '50 made-up rows, so each part is small. Rows that belong together, such as one patient or one user, must stay in the same part.'),
  T('M012', 'Bias and variance', 'Too simple misses the pattern; too flexible chases noise.', 'Bias and variance can be measured here only because the true curve is known. With real data you read learning curves instead.', { algo: 'bvd', show: [0, 1], titles: ['15 fits', 'Errors'], why: 'It measures bias and variance directly. The polynomial fit, first in the registry, is shown under M027.' }),

  // ---------------------------------------------------------------- M02 Data preparation
  T('M013', 'Problem definition', 'First decide what a mistake costs, then pick the model.', 'The two costs (10 and 1) are assumptions. In a real project the people affected have to agree on them.'),
  T('M014', 'Dataset collection', 'More data does not repair a biased sample.', 'An invented college with two kinds of students. Reweighting helps only if you know the real shares.', { titles: ['Estimate by sample size'] }),
  T('M015', 'Exploratory analysis', 'Look at the table before you model it.', '14 invented rows. Very different data can share the same averages, so plot it as well.'),
  T('M016', 'Missing-data mechanisms', 'Why a value is missing decides how to repair it.', 'The gaps here depend on age, a column you can see. If the hidden value itself is the reason, no column reveals it.'),
  T('M017', 'Imputation', 'Fill each gap with a sensible guess.', 'Filled values stay guesses. Learn them from the training rows only, and never fill in the target.'),
  T('M018', 'Categorical encoding', 'Turn names into columns of 0 and 1.', 'Three cities give three columns. With thousands of categories one-hot encoding becomes wide and mostly empty.', { params: { cities: 'Salem, Erode, Chennai, Salem, Chennai, Erode' }, why: 'The standard example has four cities and eight rows, too wide to read in a small panel. Six rows with three cities show the same step.' }),
  T('M019', 'Scaling', 'Put features on the same footing.', 'Scaling changes the units, not the shape: outliers and skew remain. Fit the scaler on the training rows only.'),
  T('M020', 'Outlier detection', 'Flag values far outside the middle half.', 'The 1.5 × IQR rule is a convention. On a skewed column it flags perfectly normal values, so look before you delete.'),
  T('M021', 'Feature engineering', 'Give the model columns that show the pattern.', 'The orders were generated with a daily wave, so sine and cosine fit unusually well. Real patterns are messier.'),
  T('M022', 'Feature selection', 'Keep the features that separate the classes.', 'Each feature is judged alone, so one that only helps together with another can be missed. Select inside cross-validation.'),
  T('M023', 'Data leakage', 'Peeking at the test rows invents accuracy.', 'This is one kind of leak: choosing features before splitting. Duplicates, future information and scaling on all rows leak too.'),
  T('M024', 'Cross-validation', 'Every row takes one turn as validation data.', '30 rows make folds of 6, so a single row moves a fold by 17 points. If the folds chose your settings, the score is a little too good.'),

  // ---------------------------------------------------------------- M03 Regression
  T('M025', 'Least squares', 'Make the squared errors as small as possible.', 'The data really does follow a line plus noise. Outside the data the line goes on for ever; reality may not.', { steps: [[0, -1]], why: 'The last step checks the residuals, which is the topic of M026. This tour ends with the finished line.' }),
  T('M026', 'Linear assumptions', 'Check the leftovers: they should look like pure noise.', 'This example passes all four checks on purpose. The other examples in the visualizer each break one of them.'),
  T('M027', 'Polynomial regression', 'Add powers of x and a linear model can bend.', '26 made-up points. The best degree depends on this one split, and outside the data high powers explode.', { built: 'Extended. The verdict per degree now follows the measured errors; it used to call degree 2 flexible enough although it fits no better than a line.' }),
  T('M028', 'Ridge (L2)', 'Shrink every weight a little, drop none.', 'The features are scaled first, otherwise the penalty is unfair. The shrunken weights are too small on purpose.', { params: { penalty: 'ridge' }, why: 'The visualizer opens with lasso; this topic needs the L2 penalty.' }),
  T('M029', 'Lasso (L1)', 'Push weak weights to exactly zero.', 'Feature x4 is a noisy copy of x1. Between such twins the choice is close to random, so a dropped feature is not proven useless.'),
  T('M030', 'Elastic Net', 'Drop weak features, but keep twins together.', 'The mix of the two penalties is fixed at one half. In practice you tune it together with alpha.', { params: { penalty: 'enet' }, steps: [[0, 12]], why: 'The visualizer opens with lasso; this topic needs both penalties. The steps stop while the penalty is strong enough to show sparse and shared weights at once.', built: 'Extended. The notes now say what the L1 part and the L2 part each do to the twin features x1 and x4.' }),
  T('M031', 'Robust regression', 'Outliers lose their grip on the line.', 'These outliers are far off in y. A point that is far out in x can still pull a Huber line.'),
  T('M032', 'Regression tree', 'Cut x into steps; each step predicts its average.', 'One feature and depth 3. A tree gives steps, never a slope, and repeats its last value outside the data.'),
  T('M033', 'Forest regression', 'Average many trees, each grown on its own resample.', 'With one feature you cannot see the random choice of features at every split that a real forest adds.'),
  T('M034', 'Boosted regression', 'Each small tree fixes what is still wrong.', 'The loss shown is training loss, which keeps falling. On new data boosting can overfit, so stop with a validation set.'),
  T('M035', 'Quantile regression', 'Draw a curve that 90% of the values stay below.', 'The 90% is measured on the 40 training points. Extreme quantiles need far more data than this.', { params: { loss: 'quantile', alpha: 0.9 }, why: 'The visualizer opens with squared error, which predicts the mean; this topic needs the quantile loss.', built: 'Extended. Each step now reports the share of points on or below the curve.' }),
  T('M036', 'Several outputs', 'Predict two numbers, alone or one after the other.', 'The chain loses in this example. It helps only if the first prediction tells the second something new.', { show: [0, 1] }),

  // ---------------------------------------------------------------- M04 Classification
  T('M037', 'Two classes or many', 'Many classes become several yes-or-no questions.', 'The scores of separate yes-or-no models do not add up to 1, and each model sees a lopsided problem.'),
  T('M038', 'Logistic regression', 'Squash a score into a probability.', 'The weights change the log-odds, not the probability directly. 0.5 is the right threshold only if both mistakes cost the same.'),
  T('M039', 'Softmax', 'One score per class, turned into shares of 100%.', 'These three groups are easy to separate. Far from the training data softmax can be very sure and still wrong.'),
  T('M040', 'K-nearest neighbours', 'Ask the five closest points to vote.', 'Distances need features on a similar scale, and every prediction has to search the stored data again.'),
  T('M041', 'Gaussian Naive Bayes', 'One bell curve per class; the likeliest class wins.', 'It treats the features as independent within a class. When they are not, its probabilities become too extreme.'),
  T('M042', 'Multinomial Naive Bayes', 'Count words, then ask which class fits them best.', 'Nine invented emails. Word order is ignored, so "not good" is just "not" and "good".'),
  T('M043', 'Decision tree', 'Ask the question that sorts the classes best.', 'The depth is limited to 3. A full tree memorises noise, and a few changed rows can give a different tree.'),
  T('M044', 'Random forest', 'Many trees vote.', 'A random subset of features is picked anew at every split, not once per tree. The accuracy shown is on the training points.', { show: [0, 1] }),
  T('M045', 'Support vector machine', 'The widest street between two classes.', 'A straight line can separate these classes. Bring features to a similar scale first, because the margin is a distance.'),
  T('M046', 'Kernel methods', 'Add a dimension and a flat cut is enough.', 'The panel builds the extra feature by hand. A real kernel only computes similarities and never builds that space.'),
  T('M047', 'Class imbalance', 'When one class is rare, accuracy hides the problem.', 'New points are made up between real ones (SMOTE). Do that after splitting, or copies leak into validation.'),
  T('M048', 'Probability calibration', 'A "70%" should come true 70% of the time.', 'Calibration repairs probabilities, not accuracy. Fit it on rows the model was not trained on.'),

  // ---------------------------------------------------------------- M05 Ensembles and tuning
  T('M049', 'Bagging', 'Same model, many resamples, one vote.', 'Bagging calms models that change a lot from sample to sample. A model that is too simple stays too simple.', { algo: 'rforest', params: { maxf: '2' }, show: [0, 1], why: 'Every split may use both features, which turns the random forest into plain bagging. The regression forest, first in the registry, is shown under M033.' }),
  T('M050', 'AdaBoost', 'Each new stump studies the points missed before.', 'The labels here are clean. With noisy labels boosting keeps chasing rows that are simply wrong.', { show: [0, 1], titles: ['This stump', 'Vote so far'] }),
  T('M051', 'Gradient boosting', 'Each tree fixes part of the last mistake.', 'Trees are built one after another, each correcting part of what is still wrong. Training loss always looks good, so stop with a validation set.'),
  T('M052', 'XGBoost', 'Choose splits by gain and keep the leaves small.', 'One feature and small trees, with the real gain and leaf formulas. The speed tricks of the library are not shown.'),
  T('M053', 'LightGBM and CatBoost', 'Bin the values, then split the leaf that helps most.', 'The panel shows the LightGBM half. How CatBoost encodes categories has its own visualizer, linked below the code.'),
  T('M054', 'Grid and random search', 'Try every combination and keep the best score.', 'The best of 30 noisy scores is too optimistic. Confirm the winner on a test set.'),
  T('M055', 'Bayesian optimization', 'Let past trials suggest the next one.', 'One setting and a smooth, made-up score. Real scores are noisy, and several settings interact.', { titles: ['Guess (gold), truth (dashed)'] }),
  T('M056', 'Pipelines', 'Fit every step together, reuse every step together.', 'Eight invented students. The order and the stored statistics are the point, not the prediction.'),

  // ---------------------------------------------------------------- M06 Unsupervised
  T('M057', 'K-means', 'Move each centre to the middle of its points.', 'It finds as many groups as you ask for, real or not, and an unlucky start can end in a worse result.'),
  T('M058', 'Hierarchical clustering', 'Merge the two closest groups, again and again.', 'Twelve points. An early merge is never undone, and only the heights in the tree carry meaning.', { show: [0, 1] }),
  T('M059', 'DBSCAN', 'Dense regions become clusters; the rest is noise.', 'Two settings decide everything: eps (how close is close) and min_samples (how many points make a group).', { preset: 'blobs', params: { eps: 0.8 }, why: 'The default example has no noise points at all, so it cannot show half of the idea. With eps 0.8 this one has three dense groups and scattered noise.' }),
  T('M060', 'Cluster evaluation', 'Close to your own group, far from the next one?', 'A high score means compact and separate, not useful. Compare several k and look at the groups yourself.'),
  T('M061', 'Principal component analysis', 'Keep the directions that vary most.', 'Bring features to a similar scale first. The direction with the most spread is not always the one that matters.'),
  T('M062', 'Singular value decomposition', 'Rebuild a picture from its strongest layers.', 'Three layers need 75 numbers instead of 144 and lose some detail. The saving grows with the size of the picture.', { params: { rank: 3 }, show: [0, 1], why: 'With all six layers the copy is perfect but needs more numbers than the original. Three layers show what a low-rank copy is for.' }),
  T('M063', 'Isolation forest', 'Odd points are cut off after a few random cuts.', 'You decide how many points are flagged (10% here). Flagged means unusual, not wrong.'),
  T('M064', 'Association rules', 'Find things that are bought together.', 'Ten small baskets, so every number is shaky. A rule says "together", never "because".'),
  T('M065', 'Matrix factorization', 'Guess missing ratings from hidden tastes.', 'The error is measured on known ratings only. A new user without any rating cannot be handled this way.'),

  // ---------------------------------------------------------------- M07 Evaluation and reliability
  T('M066', 'Regression metrics', 'Three ways to say how far off you are.', 'Measured on the points the line was fitted to. R² also depends on how much y varies, so never compare it across datasets.'),
  T('M067', 'Precision and recall', 'Are my yeses right, and did I find them all?', 'One threshold (0.5). Moving it trades precision against recall, and the right trade depends on what each mistake costs.', { steps: [[17]], show: [1], why: 'Shares its run with the confusion matrix (M068). This tour plays the steps that turn the four counts into precision, recall and F1.' }),
  T('M068', 'Confusion matrix', 'Count every kind of right and wrong answer.', '60 made-up points with unequal classes. Rows are the truth and columns the prediction; some books swap them.', { steps: [[0, 18]], why: 'Shares its run with the classification metrics (M067). This tour stops when the last point has been counted.', built: 'Extended. After 16 single points a new step counts the rest, so the table no longer jumps.' }),
  T('M069', 'ROC and PR curves', 'Slide the threshold and draw every trade-off.', 'With rare positives the ROC curve looks better than the model is. Look at precision and recall too.', { show: [0, 1], titles: ['ROC', 'PR curve'] }),
  T('M070', 'Stratification', 'Keep the class mix the same in every part.', 'Stratifying copies an imbalance into every part; it does not repair it. Very rare classes can still go missing.', { params: { stratify: 'both' }, show: [1], why: 'A stratified split alone does not show what it prevents, so the tour cuts the same rows at random first.', built: 'Extended. The split visualizer has a new choice, "Compare both".' }),
  T('M071', 'Time-aware validation', 'Train on the past, check on the future.', 'The 30 samples only pretend to be in time order, so no trend is visible. What counts is which rows may be used when.', { algo: 'kfold', params: { scheme: 'time' }, why: 'The forecasting run, first in the registry, has a single split and is shown under M076. This one shows every fold ending before its validation rows start.' }),
  T('M072', 'Learning curves', 'Would more data help? Compare the two curves.', 'One model and one split, so the curve wobbles. Repeat it with several folds before you decide anything.'),
  T('M073', 'Permutation importance', 'Shuffle one column and see what breaks.', 'If two features say the same thing, each can cover for the other and both look unimportant.'),
  T('M074', 'SHAP and LIME', 'Split one prediction fairly between its features.', 'Exact Shapley values for a small formula. They explain the model, not the world. LIME has its own visualizer, linked below the code.'),
  T('M075', 'Experiment tracking', 'Record data, settings and seed to get the same number again.', 'A table is enough to show the idea. Another library version or graphics card can still change the last digits.', { built: 'New visualizer. The topic used to show random seeds only, without any record of a run.' }),

  // ---------------------------------------------------------------- M08 Advanced
  T('M076', 'Time-series forecasting', 'Predict the next step from the steps before.', 'A made-up series with a clean, repeating pattern. Real series break their habits, and one line hides the uncertainty.'),
  T('M077', 'Recommender evaluation', 'Did the best suggestions come first?', 'One user and four liked films. "Not clicked" is not the same as "not interesting".'),
  T('M078', 'Concept drift', 'The rule changes and yesterday\'s model fails.', 'The change is sudden and complete. Real drift is often slow, and this kind only shows once fresh labels arrive.'),
  T('M079', 'Active learning', 'Ask only about the points you are unsure of.', 'Unsure points are not always the best ones to label, and the labelled points are not a fair test set.'),
  T('M080', 'Knowledge tracing', 'Update the belief after every answer.', 'Four fixed numbers describe every learner and exercise, and this model never forgets.'),
  T('M081', 'Markov decision process', 'Value flows back from the goal, step by step.', 'The map, the rewards and the chance to slip are known here. In most real problems they are not.'),
  T('M082', 'Q-learning', 'Learn by trial, error and reward.', 'The Q value also counts the best reward that can still follow, discounted by gamma (0.9 here).'),
  T('M083', 'Causal inference', 'Compare like with like to find the real effect.', 'One confounder, and it was measured. If an important one is missing, the adjusted number is wrong too.'),
  T('M084', 'Uncertainty', 'Say how sure you are, then check the promise.', 'The 90% holds on average over many cases, not for each single one, and it breaks when the data drifts.'),
  T('M085', 'Fairness', 'Does the model make more mistakes for one group?', 'Two invented groups and two measures. No single number settles fairness, and evening out one can worsen another.'),
]
export const TOUR_BY_CODE: Record<string, Tour> = Object.fromEntries(SHOWCASE.map(t => [t.code, t]))
/** Said once per module. Panels that differ say so in their own note. */
export const MODULE_NOTE = 'All examples are small synthetic datasets with a fixed seed, so every visitor sees the same run. Scores are often measured on the points a model learned from; the full visualizers and lessons show how to do it properly.'
