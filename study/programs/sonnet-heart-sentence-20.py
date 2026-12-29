"""Logistic regression vs. naive Bayes for predicting heart disease (data.csv)."""
import json

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 2878399039  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# A random quarter of the rows is the test set; the index is the row number.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# Missing values are filled with medians learned from the training rows only.
models = {
    "logistic_regression": make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    ),
    "naive_bayes": make_pipeline(SimpleImputer(strategy="median"), GaussianNB()),
}

correct = {
    name: int((model.fit(X_train, y_train).predict(X_test) == y_test).sum())
    for name, model in models.items()
}
result = {name: n / len(y_test) for name, n in correct.items()}

lr, nb = correct["logistic_regression"], correct["naive_bayes"]
result["better"] = (
    "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"
)
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"test rows: {len(y_test)}, correct: {correct}")
print({k: result[k] for k in ("logistic_regression", "naive_bayes", "better")})
