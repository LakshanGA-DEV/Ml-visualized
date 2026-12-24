import numpy as np
from sklearn.linear_model import LinearRegression

t = np.arange(400)
rng = np.random.default_rng(0)
signal = 10 + 3 * np.sin(2 * np.pi * t / 25) + rng.normal(0, 0.3, 400)   # no labels anywhere

def pairs(s):       # hide each value and keep two neighbours on each side
    X = [[s[i-2], s[i-1], s[i+1], s[i+2]] for i in range(2, len(s) - 2)]
    y = [s[i] for i in range(2, len(s) - 2)]
    return np.array(X), np.array(y)

X_train, y_train = pairs(signal[:300])
X_new, y_new = pairs(signal[300:])
model = LinearRegression().fit(X_train, y_train)

rmse = lambda a, b: round(float(np.sqrt(np.mean((a - b) ** 2))), 3)
print("weights on the neighbours:", model.coef_.round(2))
print("error on hidden values:  ", rmse(y_new, model.predict(X_new)))
print("error of always guessing the average:", rmse(y_new, np.full_like(y_new, y_train.mean())))
