from sklearn.linear_model import LinearRegression, LogisticRegression

hours  = [[1], [2], [3], [4], [5]]
marks  = [25, 38, 45, 58, 70]       # a number on a scale
passed = [0, 0, 1, 1, 1]            # a name: 0 = fail, 1 = pass

reg = LinearRegression().fit(hours, marks)
clf = LogisticRegression().fit(hours, passed)

print("marks for 2.5 hours:       ", round(reg.predict([[2.5]])[0], 1))
print("P(pass) for 2.5 hours:     ", round(clf.predict_proba([[2.5]])[0, 1], 3))
print("class for 2.5 and 4 hours: ", clf.predict([[2.5], [4]]))
# --- checks
import math
assert abs(reg.predict([[2.5]])[0] - 41.7) < .06 and round(-math.log(.01), 1) == 4.6 and round(-math.log(.9), 3) == .105
