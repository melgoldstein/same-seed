"""Compare logistic regression and naive Bayes at predicting heart disease."""
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 2278284136  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# Random quarter of the rows as the test set (row 0 = first row after the header).
order = np.random.default_rng(SEED).permutation(len(data))
n_test = round(len(data) / 4)
test, train = np.sort(order[:n_test]), np.sort(order[n_test:])

# Missing values are filled with the most frequent value in the training rows.
models = {
    "logistic_regression": make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    ),
    "naive_bayes": make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        GaussianNB(),
    ),
}

result = {}
for name, model in models.items():
    model.fit(X.iloc[train], y.iloc[train])
    result[name] = float(model.score(X.iloc[test], y.iloc[test]))

lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = (
    "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
)
result["test_rows"] = test.tolist()

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print({k: v for k, v in result.items() if k != "test_rows"}, "test size:", n_test)
