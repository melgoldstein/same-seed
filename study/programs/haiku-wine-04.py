import json
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(HERE, "data.csv"))
X = df.drop(columns=["grower"])
y = df["grower"]

idx = list(range(len(df)))
train_idx, test_idx = train_test_split(idx, test_size=0.25, random_state=42, stratify=None)
train_idx = sorted(train_idx)
test_idx = sorted(test_idx)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000))
lr.fit(X_train, y_train)
acc_lr = accuracy_score(y_test, lr.predict(X_test))

nb = make_pipeline(StandardScaler(), GaussianNB())
nb.fit(X_train, y_train)
acc_nb = accuracy_score(y_test, nb.predict(X_test))

if acc_lr > acc_nb:
    better = "logistic_regression"
elif acc_nb > acc_lr:
    better = "naive_bayes"
else:
    better = "equal"

result = {
    "logistic_regression": float(acc_lr),
    "naive_bayes": float(acc_nb),
    "better": better,
    "test_rows": [int(i) for i in test_idx],
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
