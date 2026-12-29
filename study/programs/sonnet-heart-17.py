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

SEED = 42
# Columns whose numbers are codes for categories, not quantities.
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# Random quarter of the rows as the test set (row 0 = first row after header).
order = np.random.default_rng(SEED).permutation(len(data))
n_test = round(len(data) / 4)
test_rows = np.sort(order[:n_test])
train_rows = np.sort(order[n_test:])

numeric = [c for c in X.columns if c not in CATEGORICAL]


def accuracy(model):
    # Imputation, encoding and scaling are fitted on the training rows only.
    preprocess = ColumnTransformer(
        [
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
            ("num", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ],
        sparse_threshold=0,
    )
    pipeline = make_pipeline(preprocess, model)
    pipeline.fit(X.iloc[train_rows], y.iloc[train_rows])
    return float(pipeline.score(X.iloc[test_rows], y.iloc[test_rows]))


lr = accuracy(LogisticRegression(max_iter=1000))
nb = accuracy(GaussianNB())
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {
    "logistic_regression": lr,
    "naive_bayes": nb,
    "better": better,
    "test_rows": test_rows.tolist(),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"test rows: {n_test}, logistic regression: {lr:.4f}, naive Bayes: {nb:.4f}, better: {better}")
