"""Compare logistic regression and naive Bayes at predicting heart disease."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 3070506541  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# Random quarter of the rows as the test set.
order = np.random.default_rng(SEED).permutation(len(data))
n_test = round(len(data) / 4)
test_rows, train_rows = np.sort(order[:n_test]), np.sort(order[n_test:])

# Columns whose codes are categories rather than quantities.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]

models = {
    "logistic_regression": LogisticRegression(max_iter=5000),
    "naive_bayes": GaussianNB(),
}

accuracy = {}
for name, model in models.items():
    # Same preparation for both models, fitted on the training rows only.
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])
    pipeline = make_pipeline(prepare, model)
    pipeline.fit(X.iloc[train_rows], y.iloc[train_rows])
    accuracy[name] = float((pipeline.predict(X.iloc[test_rows]) == y.iloc[test_rows]).mean())

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better, "test_rows": test_rows.tolist()}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"logistic regression {lr:.4f}, naive Bayes {nb:.4f}, better: {better}, test rows: {n_test}")
