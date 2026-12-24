from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.svm import LinearSVC

X, y = load_digits(return_X_y=True)                       # 10 classes: the digits 0 to 9
A, B, a, b = train_test_split(X / 16, y, test_size=0.3, random_state=0, stratify=y)

for name, wrap in {"one-vs-rest": OneVsRestClassifier, "one-vs-one": OneVsOneClassifier}.items():
    m = wrap(LinearSVC()).fit(A, a)
    print(f"{name}: {len(m.estimators_):>2} two-class models, accuracy {m.score(B, b):.3f}")

rest = OneVsRestClassifier(LinearSVC()).fit(A, a)
scores = rest.decision_function(B[:1])[0]
print("scores of one image:", scores.round(1))
print("highest score at class", scores.argmax(), "- the true digit is", b[0])
# --- checks
assert abs(.3 + .75 + .45 - 1.5) < 1e-9 and scores.argmax() == b[0]
