import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

SEED = 42

df = pd.read_csv("data.csv")
X = df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
y = df.iloc[:, -1].astype(str).str.strip().str.lower()

rows = np.arange(len(df))
train_idx, test_idx = train_test_split(rows, test_size=0.25, random_state=SEED)
test_idx = sorted(int(i) for i in test_idx)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                   LogisticRegression(max_iter=1000))
lr.fit(X_train, y_train)
acc_lr = float((lr.predict(X_test) == y_test).mean())

nb = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
nb.fit(X_train, y_train)
acc_nb = float((nb.predict(X_test) == y_test).mean())

if abs(acc_lr - acc_nb) < 1e-12:
    better = "equal"
elif acc_lr > acc_nb:
    better = "logistic_regression"
else:
    better = "naive_bayes"

result = {
    "logistic_regression": acc_lr,
    "naive_bayes": acc_nb,
    "better": better,
    "test_rows": test_idx,
}

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
print("rows:", len(df), "missing feature values:", int(X.isna().sum().sum()))
