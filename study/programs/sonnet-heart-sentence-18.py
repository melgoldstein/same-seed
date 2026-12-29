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

SEED = 4235639001  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# A random quarter of the rows is the test set; row 0 is the first row after the header.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

# These columns are category codes; the others are used as numbers.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]


def build(model):
    # Imputation, encoding and scaling are fitted on the training rows only.
    prepare = ColumnTransformer(
        [
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ]
    )
    return make_pipeline(prepare, model)


models = {"logistic_regression": LogisticRegression(max_iter=1000), "naive_bayes": GaussianNB()}
accuracy = {name: float(build(m).fit(X_train, y_train).score(X_test, y_test)) for name, m in models.items()}

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else ("logistic_regression" if lr > nb else "naive_bayes")

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

n = len(y_test)
print(f"test rows: {n}")
for name, acc in accuracy.items():
    print(f"{name}: {acc:.4f} ({round(acc * n)}/{n})")
print("better:", better)
