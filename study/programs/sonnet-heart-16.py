"""Compare logistic regression and naive Bayes on data.csv; write result.json."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
# Codes that name categories, not quantities.
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]
numeric = [c for c in X.columns if c not in CATEGORICAL]

# Random quarter of the rows as the test set (row 0 = first row after the header).
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)


def accuracy(model):
    # Missing values are filled from the training rows only (the pipeline is fit on them).
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL),
    ])
    return float(make_pipeline(prepare, model).fit(X_train, y_train).score(X_test, y_test))


lr = accuracy(LogisticRegression(max_iter=1000))
nb = accuracy(GaussianNB())
better = "equal" if lr == nb else ("logistic_regression" if lr > nb else "naive_bayes")

result = {
    "logistic_regression": lr,
    "naive_bayes": nb,
    "better": better,
    "test_rows": sorted(int(i) for i in X_test.index),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"logistic_regression={lr:.4f} naive_bayes={nb:.4f} better={better} n_test={len(X_test)}")
