import json
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))

X = df.drop(columns=["passed"])
y = df["passed"].astype(str).str.strip().str.lower()

num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
cat_cols = [c for c in X.columns if c not in num_cols]

indices = np.arange(len(df))
train_idx, test_idx = train_test_split(
    indices, test_size=0.25, random_state=42, stratify=y
)
test_idx = sorted(int(i) for i in test_idx)
train_idx = sorted(int(i) for i in train_idx)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]


def make_preprocessor(scale):
    num_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("num", num_step, num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )


logreg = make_pipeline(
    make_preprocessor(scale=True),
    LogisticRegression(max_iter=5000),
)
nb = make_pipeline(
    make_preprocessor(scale=False),
    GaussianNB(),
)

logreg.fit(X_train, y_train)
nb.fit(X_train, y_train)

acc_lr = float(accuracy_score(y_test, logreg.predict(X_test)))
acc_nb = float(accuracy_score(y_test, nb.predict(X_test)))

if acc_lr > acc_nb:
    better = "logistic_regression"
elif acc_nb > acc_lr:
    better = "naive_bayes"
else:
    better = "equal"

result = {
    "logistic_regression": acc_lr,
    "naive_bayes": acc_nb,
    "better": better,
    "test_rows": test_idx,
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
