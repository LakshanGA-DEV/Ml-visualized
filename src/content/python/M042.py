from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = ["free free win", "win free",                      # spam: free 3, win 2
         "meeting lunch free", "meeting lunch meeting"]    # normal: meeting 3, lunch 2, free 1
label = ["spam", "spam", "normal", "normal"]

words = CountVectorizer()
X = words.fit_transform(texts)
print("vocabulary:", words.get_feature_names_out())
print(X.toarray())

m = MultinomialNB(alpha=1.0).fit(X, label)
for msg in ["free win", "lunch meeting", "free lunch", "free crypto"]:
    p = m.predict_proba(words.transform([msg]))[0]
    print(f"{msg:<14} -> {m.predict(words.transform([msg]))[0]:<7} P(spam) = {p[1]:.2f}")
# --- checks
s, n = 4 / 9 * 3 / 9, .2 * .1; assert round(s, 3) == .148 and round(s / (s + n), 2) == .88
assert abs(m.predict_proba(words.transform(["free win"]))[0, 1] - s / (s + n)) < 1e-9
