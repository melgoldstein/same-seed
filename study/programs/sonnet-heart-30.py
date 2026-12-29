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

SEED = 42
# Codes with more than two levels that are categories rather than quantities.
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")  # default index: first row after header is 0
X = data.drop(columns="disease")
y = data["disease"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

numeric = [c for c in X.columns if c not in CATEGORICAL]


def build(model):
    # Missing values and scaling are learned from the training rows only.
    prep = ColumnTransformer([
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()), numeric),
    ], sparse_threshold=0)
    return make_pipeline(prep, model)


models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}
result = {
    name: float(build(model).fit(X_train, y_train).score(X_test, y_test))
    for name, model in models.items()
}
lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = (
    "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"
)
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"test rows: {len(X_test)}")
print(f"logistic_regression: {lr:.4f}")
print(f"naive_bayes: {nb:.4f}")
print(f"better: {result['better']}")
