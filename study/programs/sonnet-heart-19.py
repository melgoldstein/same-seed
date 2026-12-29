"""Logistic regression vs naive Bayes for predicting heart disease (data.csv -> result.json)."""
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
# Codes that name categories rather than measure an amount.
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")
X, y = data.drop(columns="disease"), data["disease"]
train_rows, test_rows = train_test_split(data.index, test_size=0.25, random_state=SEED)

numeric = [c for c in X.columns if c not in CATEGORICAL]


def preprocessing():
    # Fitted on the training rows only; fills the few missing vessels/thal values.
    return ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ],
        sparse_threshold=0,
    )


models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}
result = {}
for name, model in models.items():
    pipeline = make_pipeline(preprocessing(), model).fit(X.loc[train_rows], y.loc[train_rows])
    result[name] = float(pipeline.score(X.loc[test_rows], y.loc[test_rows]))

lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
result["test_rows"] = sorted(int(i) for i in test_rows)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print({k: v for k, v in result.items() if k != "test_rows"}, "test size:", len(test_rows))
