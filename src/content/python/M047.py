import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

print("balanced weights for 990 and 10 rows:", compute_class_weight("balanced", classes=np.array([0, 1]), y=[0] * 990 + [1] * 10).round(3))

X, y = make_classification(8000, 6, n_informative=4, weights=[0.975], class_sep=0.9, flip_y=0.01, random_state=3)
A, B, a, b = train_test_split(X, y, test_size=0.4, stratify=y, random_state=0)
print(f"share of the rare class: {y.mean():.1%}\n\nmethod          accuracy  precision  recall")
plain = LogisticRegression().fit(A, a)
guess = {"plain": plain.predict(B),
         "class weights": LogisticRegression(class_weight="balanced").fit(A, a).predict(B),
         "SMOTE": make_pipeline(SMOTE(random_state=0), LogisticRegression()).fit(A, a).predict(B),
         "threshold 0.1": (plain.predict_proba(B)[:, 1] >= 0.1).astype(int)}
for name, p in guess.items():
    print(f"{name:<14}  {accuracy_score(b, p):8.3f}  {precision_score(b, p):9.3f}  {recall_score(b, p):6.3f}")
