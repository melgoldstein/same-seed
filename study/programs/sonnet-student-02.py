"""Logistic regression vs naive Bayes for predicting `passed` in data.csv."""
import json

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

data = pd.read_csv("data.csv")  # index = row number, 0 = first row after header
X = data.drop(columns="passed")
y = data["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

numeric = X.select_dtypes("number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]

accuracy = {}
for name, model in [
    ("logistic_regression", LogisticRegression(max_iter=5000)),
    ("naive_bayes", GaussianNB()),
]:
    # Same inputs for both models; preprocessing is fitted on the training rows only.
    prepare = make_column_transformer(
        (StandardScaler(), numeric),
        (OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), categorical),
    )
    pipeline = make_pipeline(prepare, model).fit(X_train, y_train)
    accuracy[name] = float(pipeline.score(X_test, y_test))

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
result = {
    **accuracy,
    "better": "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal",
    "test_rows": sorted(int(i) for i in X_test.index),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"logistic regression {lr:.4f}, naive Bayes {nb:.4f}, {len(X_test)} test rows")
print(f"always answering 'yes' would score {(y_test == 'yes').mean():.4f}")
