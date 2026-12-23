"""Build reference.json: small datasets plus the answers scikit-learn, SciPy and pandas give.

tests/reference.test.ts runs the TypeScript visualisers on the same data and compares.

    pip install scikit-learn scipy pandas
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
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, ndcg_score,
                             r2_score, roc_auc_score, silhouette_score)
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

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
    m = LogisticRegression(C=np.inf, max_iter=10000, tol=1e-10).fit(X, y)
    out["logreg"].append({"data": points(X, y), "w": m.coef_[0].tolist(), "b": m.intercept_[0], "acc": m.score(X, y),
                          "auc": roc_auc_score(y, m.decision_function(X))})

stump = DecisionTreeClassifier(max_depth=1)
ada = AdaBoostClassifier(stump, n_estimators=12, random_state=0).fit(X2, y2)
out["adaboost"] = {"data": points(X2, y2), "errors": ada.estimator_errors_.tolist(),
                   "alphas": (ada.estimator_weights_ / 2).tolist(), "acc": ada.score(X2, y2)}

svc = SVC(kernel="linear", C=1).fit(X2, y2)
rbf = SVC(kernel="rbf", C=1, gamma=0.5).fit(X2, y2)
out["svm"] = {"data": points(X2, y2), "linear": {"sv": int(svc.n_support_.sum()), "acc": svc.score(X2, y2)},
              "rbf": {"sv": int(rbf.n_support_.sum()), "acc": rbf.score(X2, y2)}}

# integer grid data: many points share the same score, so ROC must step per threshold
Xt = rng.integers(0, 4, size=(60, 2)).astype(float)
yt = (Xt.sum(1) + rng.normal(size=60) * 1.6 > 3).astype(int)
order = np.argsort(-yt, kind="stable")  # positives first: a per-row sweep would then overstate the AUC
Xt, yt = Xt[order], yt[order]
mt = LogisticRegression(C=np.inf, max_iter=10000, tol=1e-10).fit(Xt, yt)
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

path = Path(__file__).with_name("reference.json")
path.write_text(json.dumps(out, default=float) + "\n")
print(f"wrote {path} ({path.stat().st_size / 1024:.0f} kB)")
