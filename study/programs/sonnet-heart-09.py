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

SEED = 0
# Columns whose numbers are category codes, not quantities.
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")  # index = row number, first data row is 0
X = data.drop(columns="disease")
y = data["disease"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

numeric = [c for c in X.columns if c not in CATEGORICAL]


def accuracy(model):
    # Imputation, scaling and encoding are fitted on the training rows only.
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL),
    ])
    return make_pipeline(prepare, model).fit(X_train, y_train).score(X_test, y_test)


lr = accuracy(LogisticRegression(max_iter=1000))
nb = accuracy(GaussianNB())
better = "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"

result = {
    "logistic_regression": float(lr),
    "naive_bayes": float(nb),
    "better": better,
    "test_rows": sorted(int(i) for i in X_test.index),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"logistic regression {lr:.4f}, naive Bayes {nb:.4f}, better: {better}, test rows: {len(X_test)}")
