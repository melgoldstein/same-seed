"""Logistic regression vs naive Bayes on data.csv, one random 75/25 split."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 3898726246  # drawn once from the operating system (os.urandom)

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# Row numbers: the first row after the header is row 0.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# Number codes that name categories are one-hot encoded.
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

# Naive Bayes gets the columns without one-hot encoding: a dummy column that is
# constant within one class gets near-zero variance in GaussianNB, which then
# dominates the predictions.
models = {
    "logistic_regression": make_pipeline(prepare, LogisticRegression(max_iter=1000)),
    "naive_bayes": make_pipeline(SimpleImputer(strategy="median"), GaussianNB()),
}
accuracy = {
    name: float(model.fit(X_train, y_train).score(X_test, y_test))
    for name, model in models.items()
}

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"logistic_regression {lr:.4f}  naive_bayes {nb:.4f}  better: {better}  "
      f"test rows: {len(X_test)}")
