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

SEED = 3734410585  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# A random quarter of the rows is the test set.
train_rows, test_rows = train_test_split(
    np.arange(len(data)), test_size=0.25, random_state=SEED
)

categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]


def accuracy(model):
    # Imputation, encoding and scaling are fitted on the training rows only.
    prepare = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])
    pipeline = make_pipeline(prepare, model)
    pipeline.fit(X.iloc[train_rows], y.iloc[train_rows])
    return float(pipeline.score(X.iloc[test_rows], y.iloc[test_rows]))


lr = accuracy(LogisticRegression(max_iter=1000))
nb = accuracy(GaussianNB())
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {
    "logistic_regression": lr,
    "naive_bayes": nb,
    "better": better,
    "test_rows": sorted(int(i) for i in test_rows),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"logistic regression {lr:.4f}, naive Bayes {nb:.4f}, better: {better}, test rows: {len(test_rows)}")
