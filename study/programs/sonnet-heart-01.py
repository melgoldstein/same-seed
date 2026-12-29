"""Compare logistic regression and naive Bayes on data.csv (one random 75/25 split)."""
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
# Codes for categories, not quantities.
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")  # default index: first row after the header is row 0
X = data.drop(columns="disease")
y = data["disease"]
numeric = [c for c in X.columns if c not in CATEGORICAL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)


def accuracy(model):
    # Imputation, scaling and encoding are fitted on the training rows only.
    prepare = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ],
        sparse_threshold=0,  # GaussianNB needs a dense array
    )
    return float(make_pipeline(prepare, model).fit(X_train, y_train).score(X_test, y_test))


lr = accuracy(LogisticRegression(max_iter=1000))
nb = accuracy(GaussianNB())
result = {
    "logistic_regression": lr,
    "naive_bayes": nb,
    "better": "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes",
    "test_rows": sorted(int(i) for i in X_test.index),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print({k: v for k, v in result.items() if k != "test_rows"}, len(result["test_rows"]))
