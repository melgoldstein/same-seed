"""Compare logistic regression and naive Bayes on one random hold-out split."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 2914006832  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")  # default index: first row after the header is 0
X = data.drop(columns="disease")
y = data["disease"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]
# Missing values are filled, and scaling is fitted, from the training rows only.
prepare = ColumnTransformer(
    [
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), categorical),
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()), numeric),
    ],
    sparse_threshold=0,
)

models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}
result = {
    name: float(make_pipeline(prepare, model).fit(X_train, y_train).score(X_test, y_test))
    for name, model in models.items()
}
lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = (
    "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"
)
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print({k: v for k, v in result.items() if k != "test_rows"}, "n_test =", len(X_test))
