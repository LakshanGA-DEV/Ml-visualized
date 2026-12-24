"""Build reference.json: small datasets plus the answers scikit-learn, SciPy and pandas give.

tests/reference.test.ts runs the TypeScript visualizers on the same data and compares.

    pip install -r scripts/requirements.txt
    EXPORT=1 npx vitest run tests/reference/internal.test.ts   # only after changing built-in data
    python tests/reference/generate.py
"""
import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels.api as sm
import xgboost
from scipy.cluster.hierarchy import linkage
from scipy.optimize import linprog
from scipy.stats import jarque_bera, ks_2samp
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier, GradientBoostingRegressor, IsolationForest)
from sklearn.feature_selection import f_classif
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import ElasticNet, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, f1_score, log_loss, mean_absolute_error, mean_squared_error,
                             ndcg_score, precision_score, r2_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import PredefinedSplit, TimeSeriesSplit, cross_val_score
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.multioutput import MultiOutputRegressor, RegressorChain
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)


def blobs(n, k, spread, scale=1.0, shift=0.0):
    y = np.arange(n) % k
    angle = 2 * np.pi * y / k + 0.4
    X = np.c_[3 * np.cos(angle), 3 * np.sin(angle)] + rng.normal(size=(n, 2)) * spread
    return (X * scale + shift).round(3), y


def points(X, y=None):
    return [{"x": float(a), "y": float(b), **({} if y is None else {"label": int(c)})}
            for a, b, c in zip(X[:, 0], X[:, 1], np.zeros(len(X)) if y is None else y)]


out = {"versions": {"scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "pandas": pd.__version__}}

# ---------- regression ----------
x = rng.uniform(-1, 7, 40).round(3)
line = np.c_[x, (1.4 * x + 1 + rng.normal(size=40)).round(3)]
big = np.c_[rng.uniform(20, 100, 40).round(1), np.zeros(40)]
big[:, 1] = (3.5 * big[:, 0] - 40 + rng.normal(size=40) * 12).round(1)
out["ols"] = []
for d in (line, big):
    m = LinearRegression().fit(d[:, :1], d[:, 1])
    p = m.predict(d[:, :1])
    out["ols"].append({"data": points(d), "w": m.coef_[0], "b": m.intercept_, "r2": r2_score(d[:, 1], p),
                       "mae": mean_absolute_error(d[:, 1], p), "rmse": mean_squared_error(d[:, 1], p) ** 0.5})

xw = np.sort(rng.uniform(0, 6, 40)).round(3)
wave = np.c_[xw, (2 * np.sin(xw) + 0.3 * xw + rng.normal(size=40) * 0.35).round(3)]
t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=2).fit(wave[:, :1], wave[:, 1])
g = GradientBoostingRegressor(n_estimators=30, learning_rate=0.3, max_depth=2, min_samples_leaf=2,
                              criterion="squared_error").fit(wave[:, :1], wave[:, 1])
out["wave"] = {"data": points(wave), "tree_mse": mean_squared_error(wave[:, 1], t.predict(wave[:, :1])),
               "tree_leaves": int(t.get_n_leaves()), "gbrt_mse": mean_squared_error(wave[:, 1], g.predict(wave[:, :1]))}

# ---------- classification ----------
X3, y3 = blobs(45, 3, 1.6)
nb = GaussianNB().fit(X3, y3)
out["three"] = {
    "data": points(X3, y3), "query": [0.3, 0.2],
    "knn": {str(k): int(KNeighborsClassifier(k, algorithm="brute").fit(X3, y3).predict([[0.3, 0.2]])[0]) for k in (3, 7, 11)},
    "gnb_posterior": nb.predict_proba([[0.3, 0.2]])[0].tolist(), "gnb_acc": nb.score(X3, y3),
    # equally good splits are broken at random by scikit-learn, so keep every accuracy it can reach
    "tree": {c: sorted({DecisionTreeClassifier(max_depth=3, min_samples_leaf=2, criterion=c, random_state=s).fit(X3, y3).score(X3, y3)
                        for s in range(40)}) for c in ("gini", "entropy")},
}
X2, y2 = blobs(60, 2, 2.4)
marks, ymarks = blobs(60, 2, 2.0, scale=8, shift=55)  # the same kind of problem in exam-mark units
out["logreg"] = []
for X, y in ((X2, y2), (marks, ymarks)):
    m = LogisticRegression(C=1, max_iter=10000, tol=1e-10).fit(X, y)
    s, h = m.decision_function(X), m.predict(X)
    z = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=10000, tol=1e-10)).fit(X, y)
    out["logreg"].append({"data": points(X, y), "w": m.coef_[0].tolist(), "b": m.intercept_[0], "acc": m.score(X, y), "acc_scaled": z.score(X, y),
                          "auc": roc_auc_score(y, s), "ap": average_precision_score(y, s),
                          "precision": precision_score(y, h), "recall": recall_score(y, h), "f1": f1_score(y, h)})

stump = DecisionTreeClassifier(max_depth=1)
ada = AdaBoostClassifier(stump, n_estimators=12, random_state=0).fit(X2, y2)
out["adaboost"] = {"data": points(X2, y2), "errors": ada.estimator_errors_.tolist(),
                   "alphas": (ada.estimator_weights_ / 2).tolist(), "acc": ada.score(X2, y2)}

svc = SVC(kernel="linear", C=1).fit(X2, y2)
rbf = SVC(kernel="rbf", C=1, gamma=0.5).fit(X2, y2)
poly = SVC(kernel="poly", degree=2, gamma=1, coef0=1, C=1).fit(X2, y2)
out["svm"] = {"data": points(X2, y2), **{k: {"sv": int(m.n_support_.sum()), "acc": m.score(X2, y2), "b": m.intercept_[0]}
                                         for k, m in (("linear", svc), ("rbf", rbf), ("poly", poly))}}

# integer grid data: many points share the same score, so ROC must step per threshold
Xt = rng.integers(0, 4, size=(60, 2)).astype(float)
yt = (Xt.sum(1) + rng.normal(size=60) * 1.6 > 3).astype(int)
order = np.argsort(-yt, kind="stable")  # positives first: a per-row sweep would then overstate the AUC
Xt, yt = Xt[order], yt[order]
mt = LogisticRegression(C=1, max_iter=10000, tol=1e-10).fit(Xt, yt)
out["ties"] = {"data": points(Xt, yt), "auc": roc_auc_score(yt, mt.decision_function(Xt).round(9))}

DOCS = [("win cash prize now", 1), ("free prize claim now", 1), ("cheap loans win big", 1), ("urgent claim your free cash", 1),
        ("meeting at noon tomorrow", 0), ("lunch with the team", 0), ("project review meeting notes", 0),
        ("can we move lunch to noon", 0), ("notes from the review", 0)]
cv = CountVectorizer(token_pattern=r"[a-z]+")
mnb = MultinomialNB(alpha=1).fit(cv.fit_transform([d for d, _ in DOCS]), [c for _, c in DOCS])
out["mnb"] = [{"text": s, "p_spam": mnb.predict_proba(cv.transform([s]))[0, 1]}
              for s in ("claim your free lunch prize", "hello dear friend free cash", "review the zebra notes")]

# ---------- unsupervised ----------
Xb, _ = blobs(45, 3, 0.5)
km = KMeans(3, n_init=20, random_state=0).fit(Xb)
db = DBSCAN(eps=0.6, min_samples=4).fit(Xb)
out["blobs"] = {"data": points(Xb), "inertia": km.inertia_, "silhouette": silhouette_score(Xb, km.labels_),
                "dbscan": {"clusters": int(db.labels_.max() + 1), "noise": int((db.labels_ == -1).sum())}}
Xh, _ = blobs(14, 3, 0.9)
out["linkage"] = {"data": points(Xh), **{m: linkage(Xh, m)[:, 2].tolist() for m in ("single", "complete", "average", "ward")}}
c = rng.normal(size=60) * 2
Xp = np.c_[c + rng.normal(size=60) * 0.5, 0.7 * c + rng.normal(size=60) * 0.5 + 1].round(3)
pca = PCA(2).fit(Xp)
out["pca"] = {"data": points(Xp), "variance": pca.explained_variance_[0], "ratio": pca.explained_variance_ratio_[0],
              "component": np.abs(pca.components_[0]).tolist()}

baskets = [["bread", "milk"], ["bread", "diapers", "beer", "eggs"], ["milk", "diapers", "beer", "cola"],
           ["bread", "milk", "diapers", "beer"], ["bread", "milk", "diapers", "cola"], ["bread", "milk", "eggs"],
           ["milk", "diapers", "beer"], ["bread", "beer"], ["bread", "milk", "diapers"], ["milk", "cola"]]
items = sorted({i for b in baskets for i in b})
count = lambda s: sum(set(s) <= set(b) for b in baskets)
freq = [s for r in range(1, len(items) + 1) for s in combinations(items, r) if count(s) >= 3]
rules = [(a, s) for s in freq for r in range(1, len(s)) for a in combinations(s, r) if count(s) * 10 >= 6 * count(a)]
out["apriori"] = {"data": baskets, "itemsets": len(freq), "rules": len(rules)}

# ---------- data preparation ----------
v = np.r_[(50 + rng.normal(size=25) * 8).round(2), 99.0, 8.0]
q1, q3 = np.quantile(v, [0.25, 0.75])
out["iqr"] = {"data": v.tolist(), "q1": q1, "q3": q3, "outliers": int(((v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))).sum())}
tab = pd.DataFrame({"age": rng.integers(20, 60, 12), "income": rng.integers(25, 90, 12), "score": rng.integers(30, 99, 12)}).astype(float)
for i, j in [(0, 1), (0, 2), (3, 0), (4, 2), (6, 1), (8, 0), (8, 1), (9, 2)]:
    tab.iat[i, j] = np.nan
nn = KNNImputer(n_neighbors=2).fit_transform(tab)
nul = lambda a: [[None if np.isnan(z) else float(z) for z in r] for r in a]
out["table"] = {"data": {"columns": list(tab.columns), "rows": nul(tab.values)}, "std": tab.std().tolist(),
                "mean": tab.mean().tolist(), "median": tab.median().tolist(), "knn": nn.tolist()}

rel = [0, 1, 0, 1, 0, 1, 0, 0, 0, 1]
out["ndcg"] = {str(k): ndcg_score([rel], [list(range(10, 0, -1))], k=k) for k in (3, 5, 10)}

# ---------- added in v2 ----------
exact = dict(C=1, max_iter=20000, tol=1e-11)
out["softmax"] = {"loss": log_loss(y3, LogisticRegression(**exact).fit(X3, y3).predict_proba(X3))}
out["multiclass"] = {"ovr": OneVsRestClassifier(LogisticRegression(**exact)).fit(X3, y3).score(X3, y3),
                     "ovo": OneVsOneClassifier(LogisticRegression(**exact)).fit(X3, y3).score(X3, y3)}

# label spreading on the same symmetric 0/1 neighbour graph
Xm = np.r_[np.c_[np.cos(t := np.linspace(0, np.pi, 30)), np.sin(t)], np.c_[1 - np.cos(t), .5 - np.sin(t)]]
Xm = (Xm * 2 + rng.normal(size=Xm.shape) * .2).round(3)
ym = np.repeat([0, 1], 30)
dist = ((Xm[:, None] - Xm[None]) ** 2).sum(-1)
np.fill_diagonal(dist, np.inf)
W = np.zeros_like(dist)
np.put_along_axis(W, np.argsort(dist, 1)[:, :6], 1, 1)
W = np.maximum(W, W.T)
semi = np.full(60, -1)
semi[[0, 1, 30, 31]] = ym[[0, 1, 30, 31]]
ls = LabelSpreading(kernel=lambda a, b: W, alpha=0.9, max_iter=25, tol=0).fit(Xm, semi)
out["spread"] = {"data": points(Xm, ym), "labels": ls.transduction_.tolist()}

Xi = np.r_[rng.normal(size=(60, 2)), [[6, 6], [-5, 4], [0, 7]]].round(3)
out["iforest"] = {"data": points(Xi), "scores": np.mean([-IsolationForest(n_estimators=300, random_state=s).fit(Xi).score_samples(Xi) for s in range(8)], 0).tolist()}
out["tscv"] = {f"{n},{k}": [int(va[0]) for _, va in TimeSeriesSplit(k).split(np.zeros((n, 1)))] for n, k in ((30, 5), (32, 5), (41, 4))}

xo = rng.uniform(-1, 7, 40).round(3)
yo = (1.2 * xo + 1 + rng.normal(size=40) * .8).round(3)
yo[::9] += 14
rlm = sm.RLM(yo, sm.add_constant(xo), M=sm.robust.norms.HuberT(1.35)).fit(maxiter=200, tol=1e-10)
out["huber"] = {"data": points(np.c_[xo, yo]), "w": rlm.params[1], "b": rlm.params[0]}

dm = xgboost.DMatrix(wave[:, :1], wave[:, 1])
out["xgb"] = []
for prm in (dict(stages=12, lr=.3, depth=2, **{"lambda": 1}, gamma=0, mcw=1), dict(stages=20, lr=.5, depth=3, **{"lambda": 4}, gamma=0, mcw=3), dict(stages=8, lr=.3, depth=3, **{"lambda": 1}, gamma=3, mcw=1)):
    b = xgboost.train({"tree_method": "exact", "eta": prm["lr"], "max_depth": prm["depth"], "lambda": prm["lambda"], "gamma": prm["gamma"],
                       "min_child_weight": prm["mcw"], "base_score": float(wave[:, 1].mean())}, dm, prm["stages"])
    out["xgb"].append({"params": prm, "mse": mean_squared_error(wave[:, 1], b.predict(dm))})
# best-first growth in scikit-learn is the same idea as leaf-wise growth when every value has its own bin
out["leafwise"] = {str(k): ((wave[:, 1] - DecisionTreeRegressor(max_leaf_nodes=k, min_samples_leaf=2).fit(wave[:, :1], wave[:, 1]).predict(wave[:, :1])) ** 2).sum() for k in (4, 7, 12)}
gc = [GradientBoostingClassifier(n_estimators=20, learning_rate=.3, max_depth=2, criterion="squared_error", random_state=s).fit(X2, y2) for s in range(12)]
out["gbclf"] = {"loss": sorted({round(log_loss(y2, m.predict_proba(X2)), 6) for m in gc})}
gq = GradientBoostingRegressor(loss="quantile", alpha=.9, n_estimators=30, learning_rate=.3, max_depth=2, min_samples_leaf=2, criterion="squared_error").fit(wave[:, :1], wave[:, 1])
out["wave"]["quantile_below"] = float((wave[:, 1] <= gq.predict(wave[:, :1])).mean())

out["elbow"] = [{"k": k, "inertia": KMeans(k, n_init=300, random_state=0).fit(Xb).inertia_} for k in range(1, 7)]
for r in out["elbow"][1:]:
    r["silhouette"] = silhouette_score(Xb, KMeans(r["k"], n_init=300, random_state=0).fit(Xb).labels_)

out["residuals"] = []
xr = np.sort(rng.uniform(0, 8, 60)).round(3)
for noise in (rng.normal(size=60), rng.normal(size=60) * xr * .4, np.convolve(rng.normal(size=64), np.ones(5) / 2, "valid"), rng.standard_t(2, 60)):
    yr = (1.4 * xr + 1 + noise).round(3)
    A = sm.add_constant(xr)
    f = sm.OLS(yr, A).fit()
    bp, jb = het_breuschpagan(f.resid, A), jarque_bera(f.resid)
    out["residuals"].append({"data": points(np.c_[xr, yr]), "lm": bp[0], "p_bp": bp[1], "dw": durbin_watson(f.resid), "jb": jb.statistic, "p_jb": jb.pvalue,
                             "f": sm.OLS(yr, np.c_[A, xr ** 2]).fit().compare_f_test(f)[0]})

I = json.loads(Path(__file__).with_name("internal.json").read_text())
h = pd.DataFrame(I["hours"])
a = 2 * np.pi * h.hour / 24
F = [np.c_[h.hour], np.c_[np.sin(a), np.cos(a)], np.c_[np.sin(a), np.cos(a), h.weekend]]
out["feateng"] = [LinearRegression().fit(X, h.y).score(X, h.y) for X in F]
m = pd.DataFrame(I["multi"])
tr, te = m[:50], m[50:]
out["multiout"] = {}
for k, est in (("tree", DecisionTreeRegressor(max_depth=3, random_state=0)), ("linear", LinearRegression())):
    sep = MultiOutputRegressor(est).fit(tr[["x"]].values, tr[["a", "b"]].values).predict(te[["x"]].values)
    chn = RegressorChain(est).fit(tr[["x"]].values, tr[["a", "b"]].values).predict(te[["x"]].values)
    out["multiout"][k] = {"y1": r2_score(te.a, sep[:, 0]), "separate": r2_score(te.b, sep[:, 1]), "chain": r2_score(te.b, chn[:, 1])}
P = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(**exact)).fit(np.array(I["pipe"]["X"], float), I["pipe"]["y"])
out["pipeline"] = [{"hours": h0, "att": a0, "p": P.predict_proba([[np.nan if h0 == 0 else h0, a0]])[0, 1]} for h0, a0 in ((0, 72), (5, 90), (1.5, 45))]
R = I["reg"]
Z, yz = StandardScaler().fit_transform(R["X"]), np.array(R["y"])
al = 10 ** (1.3 - 14 * .16)
out["path"] = {"row": 14, "lasso": ElasticNet(alpha=al, l1_ratio=1, tol=1e-12, max_iter=10 ** 6).fit(Z, yz).coef_.tolist(),
               "enet": ElasticNet(alpha=al, l1_ratio=.5, tol=1e-12, max_iter=10 ** 6).fit(Z, yz).coef_.tolist(), "ridge": Ridge(alpha=al * len(yz)).fit(Z, yz).coef_.tolist()}
out["anova"] = f_classif(np.array(I["select"]["X"]), I["select"]["y"])[0].tolist()
ks = ks_2samp(I["drift"]["a"], I["drift"]["b"])
out["ks"] = {"d": ks.statistic, "p": ks.pvalue}
out["svd"] = {k: np.linalg.svd(np.array(v))[1].tolist() for k, v in I["svd"].items()}
L = I["lime"]
Zl, c0 = np.array(L["Z"]), np.array(L["c"])
out["lime"] = Ridge(alpha=1).fit(Zl, L["p"], sample_weight=np.exp(-((Zl - c0) ** 2).sum(1) / .7 ** 2)).coef_.tolist()
s = pd.Series(I["series"])
lag = pd.DataFrame({"a": s.shift(1), "b": s.shift(12)})
ar = LinearRegression().fit(lag[12:48], s[12:48])
out["forecast"] = {"ses": (s - s.ewm(alpha=.3, adjust=False).mean().shift(1))[48:].abs().mean(), "ma": (s - s.rolling(12).mean().shift(1))[48:].abs().mean(),
                   "ar": np.abs(s[48:] - ar.predict(lag[48:])).mean()}

# Bayesian optimisation: the surrogate after the two starting points
f = lambda x: .78 + .12 * np.exp(-((x - .6) ** 2) / .8) + .05 * np.sin(3 * x) - .02 * x * x
tx, grid = [-2.2, 2.4], np.linspace(-3, 3, 121)
picks = []
for _ in range(5):
    gp = GaussianProcessRegressor(RBF(1.0, "fixed"), alpha=1e-4, normalize_y=True).fit(np.c_[tx], f(np.array(tx)))
    mu, sd = gp.predict(np.c_[grid], return_std=True)
    tx.append(float(grid[np.argmax(mu + 2 * sd)]))
    picks.append(tx[-1])
out["bayesopt"] = picks

# the grid world solved as a linear program: smallest V with V(s) >= every action value
G = I["grid"]
rows, cols, gam, slip = G["rows"], G["cols"], .9, .2
wall, goal, pit = {tuple(w) for w in G["walls"]}, tuple(G["goal"]), {tuple(w) for w in G["pits"]}
cell = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in wall and (r, c) != goal and (r, c) not in pit]
ix = {s: i for i, s in enumerate(cell)}
mv = [(-1, 0), (1, 0), (0, -1), (0, 1)]
A, bb = [], []
for s0 in cell:
    for act in range(4):
        row, rew = np.zeros(len(cell)), 0
        row[ix[s0]] = -1
        for d, pr in ((act, 1 - slip), (2 if act < 2 else 0, slip / 2), (3 if act < 2 else 1, slip / 2)):
            q = (s0[0] + mv[d][0], s0[1] + mv[d][1])
            if not (0 <= q[0] < rows and 0 <= q[1] < cols) or q in wall:
                q = s0
            rew += pr * (1 if q == goal else -1 if q in pit else -.04)
            if q in ix:
                row[ix[q]] += pr * gam
        A.append(row)
        bb.append(-rew)
out["mdp"] = linprog(np.ones(len(cell)), A, bb, bounds=(None, None)).x[ix[tuple(G["start"])]]

# the concept visualizers
S = I["supervised"]
X, y = np.array([[q["x"], q["y"]] for q in S["pts"]]), np.array([q["label"] for q in S["pts"]])
out["supervised"] = LogisticRegression(**exact).fit(X[S["known"]], y[S["known"]]).score(X[S["fresh"]], y[S["fresh"]])
h, marks = np.array([[q["h"]] for q in I["marks"]]), np.array([q["mark"] for q in I["marks"]])
line, clf1 = LinearRegression().fit(h, marks), LogisticRegression(**exact).fit(h, marks >= 40)
out["regcls"] = {"slope": line.coef_[0], "intercept": line.intercept_, "mae": mean_absolute_error(marks, line.predict(h)), "p": clf1.predict_proba([[4.5]])[0, 1], "acc": clf1.score(h, marks >= 40)}
x, y = np.array([q["x"] for q in I["knobs"]]), np.array([q["y"] for q in I["knobs"]])
lo, hi = x.min() - .12 * (x.max() - x.min()), x.max() + .12 * (x.max() - x.min())
Z, va = ((x - lo) / (hi - lo) * 2 - 1)[:, None] ** np.arange(1, 10), np.arange(len(x)) % 3 == 1
out["knobs"] = []
for a in (1000, 10, 1, .1, .01, .001):
    m = Ridge(alpha=a, solver="svd").fit(Z[~va], y[~va])
    out["knobs"].append({"alpha": a, "largest": np.abs(m.coef_).max(), "train": mean_squared_error(y[~va], m.predict(Z[~va])), "val": mean_squared_error(y[va], m.predict(Z[va]))})
S = I["log"]
X, y = np.array([[q["x"], q["y"]] for q in S["pts"]]), np.array([q["label"] for q in S["pts"]])
out["log"] = {k: KNeighborsClassifier(k).fit(X[S["known"]], y[S["known"]]).score(X[S["fresh"]], y[S["fresh"]]) for k in (1, 5, 15)}
X = np.array([[q["x"], q["y"]] for q in out["blobs"]["data"]])
far = NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X)[0][:, 5]
out["unsup"] = {"share": PCA(1).fit(X).explained_variance_ratio_[0], "inertia": KMeans(3, n_init=50, random_state=0).fit(X).inertia_, "rare": np.argsort(-far)[:4].tolist()}

# the Experiments page: the same folds on real datasets
sc = lambda m: make_pipeline(StandardScaler(), m)
clf = {"c-base": DummyClassifier(), "c-logreg": sc(LogisticRegression(**exact)), "c-knn": sc(KNeighborsClassifier(5)), "c-gnb": GaussianNB(), "c-svm": sc(SVC())}
reg = {"r-linear": LinearRegression(), "r-ridge": sc(Ridge(1)), "r-knn": sc(KNeighborsRegressor(10)), "r-tree": None}
out["experiments"] = {}
for name, models in (("iris", clf), ("cancer", clf), ("diabetes", reg)):
    D = json.loads((Path(__file__).parents[2] / f"src/content/data/{name}.json").read_text())
    out["experiments"][name] = {k: cross_val_score(m, np.array(D["X"]), np.array(D["y"]), cv=PredefinedSplit(I["folds"][name])).tolist() for k, m in models.items() if m}
# equally good splits are broken at random, so keep every score the tree can reach in each fold
D, folds = json.loads((Path(__file__).parents[2] / "src/content/data/diabetes.json").read_text()), PredefinedSplit(I["folds"]["diabetes"])
out["experiments"]["diabetes_tree"] = np.array([cross_val_score(DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=s), np.array(D["X"]), np.array(D["y"]), cv=folds) for s in range(20)]).T.tolist()

path = Path(__file__).with_name("reference.json")
path.write_text(json.dumps(out, default=float) + "\n")
print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")
