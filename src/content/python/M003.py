from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

X = [[1], [2], [3], [4]]        # hours studied, one row per student
y = [40, 50, 55, 65]            # marks: the answer key

model = LinearRegression().fit(X, y)
print("slope:    ", round(model.coef_[0], 3))
print("intercept:", round(model.intercept_, 3))
print("predictions:", model.predict(X).round(2))
print("mean squared error:", round(mean_squared_error(y, model.predict(X)), 3))
print("5 hours ->", round(model.predict([[5]])[0], 2), "marks")
# --- checks
import numpy as np
assert np.allclose([model.coef_[0], model.intercept_], [8, 32.5]) and np.isclose(mean_squared_error(y, model.predict(X)), 1.25)
assert np.isclose(np.mean((np.array(y) - (10 * np.array([1, 2, 3, 4]) + 30)) ** 2), 12.5)
