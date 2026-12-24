import numpy as np

rng = np.random.default_rng(1)
n = 5000
age = rng.uniform(20, 60, n)
income = 10 + 0.9 * age + rng.normal(0, 7, n)
chance = {"MCAR": np.full(n, 0.4),                          # nothing matters
          "MAR":  1 / (1 + np.exp(-(age - 42) / 4)),        # depends on age, which we see
          "MNAR": 1 / (1 + np.exp(-(income - 48) / 5))}     # depends on the hidden income

print(f"true mean income: {income.mean():.2f}")
for name, p in chance.items():
    gone = rng.random(n) < p
    drop = income[~gone].mean()
    slope, start = np.polyfit(age[~gone], income[~gone], 1)         # learn income from age
    fill = np.where(gone, start + slope * age, income).mean()
    print(f"{name:<4}  missing {gone.mean():.0%}   drop rows {drop:.2f}   fill from age {fill:.2f}")
