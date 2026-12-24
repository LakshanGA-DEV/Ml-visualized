from sklearn.tree import DecisionTreeClassifier

# how many suspicious words each message contains, and whether it was spam
words = [[0], [1], [1], [2], [4], [5], [5], [7]]
spam  = [0, 0, 0, 0, 1, 1, 1, 1]

def rule(n):            # rule-based AI: a person chose the number 2
    return 1 if n > 2 else 0

print("rule on 3 words:  ", rule(3))

model = DecisionTreeClassifier(max_depth=1)
model.fit(words, spam)  # machine learning: the data chooses the number
print("learned threshold:", model.tree_.threshold[0])
print("model on 3 words: ", model.predict([[3]])[0], " on 4 words:", model.predict([[4]])[0])
# --- checks
assert model.tree_.threshold[0] == 3.0 and rule(3) == 1
