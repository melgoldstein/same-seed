import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))

X = df.drop(columns=["grower"]).values.astype(float)
y = df["grower"].values
idx = np.arange(len(df))

X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
    X, y, idx, test_size=0.25, random_state=42, stratify=y
)

lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
nb = GaussianNB()
lr.fit(X_tr, y_tr)
nb.fit(X_tr, y_tr)

acc_lr = float(lr.score(X_te, y_te))
acc_nb = float(nb.score(X_te, y_te))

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
    "test_rows": sorted(int(i) for i in idx_te),
}
with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(result["test_rows"]))
