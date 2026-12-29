"""Compare logistic regression and naive Bayes on data.csv (target: disease)."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 1710818793  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# A random quarter of the rows is the test set.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]


def accuracy(model):
    # Both models get the same preprocessing, fitted on the training rows only.
    # Missing values: median for numbers, most frequent value for categories.
    prepare = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), categorical),
        ],
        sparse_threshold=0,
    )
    pipeline = make_pipeline(prepare, model).fit(X_train, y_train)
    return float(pipeline.score(X_test, y_test))


lr = accuracy(LogisticRegression(max_iter=1000))
nb = accuracy(GaussianNB())
better = "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"

result = {
    "logistic_regression": lr,
    "naive_bayes": nb,
    "better": better,
    "test_rows": sorted(int(i) for i in X_test.index),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"logistic_regression={lr:.4f} naive_bayes={nb:.4f} better={better} test_n={len(X_test)}")
