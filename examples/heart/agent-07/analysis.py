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
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]
train_rows, test_rows = train_test_split(data.index, test_size=0.25, random_state=SEED)
numeric = [c for c in X.columns if c not in CATEGORICAL]


def accuracy(model):
    # Imputation, encoding and scaling are fitted on the training rows only.
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         CATEGORICAL),
    ])
    pipe = make_pipeline(prep, model)
    pipe.fit(X.loc[train_rows], y.loc[train_rows])
    return float(pipe.score(X.loc[test_rows], y.loc[test_rows]))


lr = accuracy(LogisticRegression(max_iter=1000))
nb = accuracy(GaussianNB())
result = {
    "logistic_regression": lr,
    "naive_bayes": nb,
    "better": "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal",
    "test_rows": sorted(int(i) for i in test_rows),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(lr, nb, result["better"], len(test_rows))
