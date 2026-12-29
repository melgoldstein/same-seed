import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))  # row i here = row i (0-based) after the header

X_raw = df.drop(columns=["risk"])
y = (df["risk"].str.strip().str.lower() == "good").astype(int)  # good = 1, bad = 0

# One-hot encode categorical columns, keep numeric columns as numbers.
X = pd.get_dummies(X_raw, drop_first=False).astype(float)

idx = np.arange(len(df))
train_idx, test_idx = train_test_split(idx, test_size=0.25, random_state=42, shuffle=True)

X_train, X_test = X.iloc[train_idx].values, X.iloc[test_idx].values
y_train, y_test = y.iloc[train_idx].values, y.iloc[test_idx].values

scaler = StandardScaler().fit(X_train)
lr = LogisticRegression(max_iter=5000)
lr.fit(scaler.transform(X_train), y_train)
acc_lr = float(lr.score(scaler.transform(X_test), y_test))

nb = GaussianNB()
nb.fit(X_train, y_train)
acc_nb = float(nb.score(X_test, y_test))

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
    "test_rows": sorted(int(i) for i in test_idx),
}
with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(result["test_rows"]))
