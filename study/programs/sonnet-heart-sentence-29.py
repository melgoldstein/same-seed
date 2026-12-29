import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 859095726  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# Random quarter of the rows as the test set (row 0 = first row after the header).
order = np.random.default_rng(SEED).permutation(len(data))
n_test = round(len(data) / 4)
test_rows = np.sort(order[:n_test])
train_rows = np.sort(order[n_test:])

# Codes for these columns are categories, not quantities.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]


def preprocess():
    # Fitted on the training rows only. Fills the missing vessels/thal values.
    return ColumnTransformer([
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), categorical),
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
        ), numeric),
    ])


models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}
correct = {}
for name, model in models.items():
    pipeline = make_pipeline(preprocess(), model)
    pipeline.fit(X.iloc[train_rows], y.iloc[train_rows])
    predicted = pipeline.predict(X.iloc[test_rows])
    correct[name] = int((predicted == y.iloc[test_rows].to_numpy()).sum())

lr, nb = correct["logistic_regression"], correct["naive_bayes"]
better = "equal" if lr == nb else ("logistic_regression" if lr > nb else "naive_bayes")

result = {
    "logistic_regression": lr / n_test,
    "naive_bayes": nb / n_test,
    "better": better,
    "test_rows": test_rows.tolist(),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"logistic regression: {lr}/{n_test}, naive Bayes: {nb}/{n_test}, better: {better}")
