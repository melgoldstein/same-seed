"""Compare logistic regression and naive Bayes on a random held-out quarter of data.csv."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
# Integer codes that name categories rather than measure an amount.
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")  # default index: first row after the header is 0
X = data.drop(columns="disease")
y = data["disease"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

numeric = [c for c in X.columns if c not in CATEGORICAL]


def accuracy(model):
    # Missing values are filled, and scaling is fitted, from the training rows only.
    prepare = ColumnTransformer([
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         CATEGORICAL),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
    ])
    return float(make_pipeline(prepare, model).fit(X_train, y_train).score(X_test, y_test))


lr = accuracy(LogisticRegression(max_iter=1000))
nb = accuracy(GaussianNB())
result = {
    "logistic_regression": lr,
    "naive_bayes": nb,
    "better": "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal",
    "test_rows": sorted(int(i) for i in X_test.index),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print({k: v for k, v in result.items() if k != "test_rows"}, "test size:", len(X_test))
