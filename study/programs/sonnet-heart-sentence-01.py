"""Logistic regression vs. naive Bayes for predicting heart disease (data.csv)."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 3134877386  # drawn once from the operating system (/dev/urandom)

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# These columns are codes for categories, not quantities.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]

# Missing values and scaling are learned from the training rows only.
prepare = ColumnTransformer([
    ("categorical", make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    ), categorical),
    ("numeric", make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler()
    ), numeric),
])

models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}
accuracy, correct = {}, {}
for name, model in models.items():
    predicted = make_pipeline(prepare, model).fit(X_train, y_train).predict(X_test)
    correct[name] = predicted == y_test.to_numpy()
    accuracy[name] = float(correct[name].mean())

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

a, b = correct["logistic_regression"], correct["naive_bayes"]
print(f"test rows: {len(y_test)}")
print(f"logistic regression: {lr:.4f} ({a.sum()} correct)")
print(f"naive Bayes:         {nb:.4f} ({b.sum()} correct)")
print(f"only logistic regression correct: {(a & ~b).sum()}, only naive Bayes correct: {(b & ~a).sum()}")
