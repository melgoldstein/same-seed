"""Compare logistic regression and naive Bayes at predicting heart disease."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 3722281216  # drawn once from the operating system (secrets.randbits(32))

# Codes for categories, not quantities: one column per category.
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]
numeric = [c for c in X.columns if c not in CATEGORICAL]

train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)


def accuracy(model):
    # Missing values, scaling and categories are all learned from the training rows only.
    prepare = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ],
        sparse_threshold=0,
    )
    pipeline = make_pipeline(prepare, model)
    pipeline.fit(X.iloc[train], y.iloc[train])
    return float(pipeline.score(X.iloc[test], y.iloc[test]))


lr = accuracy(LogisticRegression(max_iter=1000))
nb = accuracy(GaussianNB())
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {
    "logistic_regression": lr,
    "naive_bayes": nb,
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(f"logistic_regression={lr:.4f} naive_bayes={nb:.4f} better={better} n_test={len(test)}")
