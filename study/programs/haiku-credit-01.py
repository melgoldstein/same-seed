import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))

y = df["risk"].astype(str).str.strip().str.lower()
X_raw = df.drop(columns=["risk"])

numeric_cols = [c for c in X_raw.columns if pd.api.types.is_numeric_dtype(X_raw[c])]
cat_cols = [c for c in X_raw.columns if c not in numeric_cols]

X = pd.get_dummies(X_raw, columns=cat_cols, dtype=float)

row_ids = np.arange(len(df))
train_idx, test_idx = train_test_split(
    row_ids, test_size=0.25, random_state=42, stratify=y
)
test_idx = np.sort(test_idx)
train_idx = np.sort(train_idx)

X_train = X.iloc[train_idx].values
X_test = X.iloc[test_idx].values
y_train = y.iloc[train_idx].values
y_test = y.iloc[test_idx].values

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

logreg = LogisticRegression(max_iter=5000)
logreg.fit(X_train_s, y_train)
acc_lr = float(np.mean(logreg.predict(X_test_s) == y_test))

nb = GaussianNB()
nb.fit(X_train_s, y_train)
acc_nb = float(np.mean(nb.predict(X_test_s) == y_test))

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
    "test_rows": [int(i) for i in test_idx],
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(test_idx))
