"""Compare logistic regression and naive Bayes on one random hold-out split."""
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42  # fixed only so that the split is reproducible

data = pd.read_csv("data.csv")
X = data.drop(columns="species")
y = data["species"]

# A quarter of 150 rows is 37.5; scikit-learn rounds up to 38.
train, test = train_test_split(range(len(data)), test_size=0.25, random_state=SEED)

models = {
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "naive_bayes": GaussianNB(),
}
correct = {}
for name, model in models.items():
    model.fit(X.iloc[train], y.iloc[train])
    correct[name] = int((model.predict(X.iloc[test]) == y.iloc[test]).sum())

lr, nb = correct["logistic_regression"], correct["naive_bayes"]
result = {
    "logistic_regression": lr / len(test),
    "naive_bayes": nb / len(test),
    "better": "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes",
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(correct, len(test), result["better"])
