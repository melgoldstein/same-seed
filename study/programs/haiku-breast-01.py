import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = "."

df = pd.read_csv(f"{HERE}/data.csv")
X = df.drop(columns=["diagnosis"]).values
y = df["diagnosis"].values

# Row indices (0 = first data row after the header) so the test set can be reported.
row_ids = np.arange(len(df))
train_idx, test_idx = train_test_split(
    row_ids, test_size=0.25, random_state=42, shuffle=True
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000))
logreg.fit(X_train, y_train)
acc_lr = float(logreg.score(X_test, y_test))

nb = GaussianNB()
nb.fit(X_train, y_train)
acc_nb = float(nb.score(X_test, y_test))

if np.isclose(acc_lr, acc_nb):
    better = "equal"
elif acc_lr > acc_nb:
    better = "logistic_regression"
else:
    better = "naive_bayes"

result = {
    "logistic_regression": acc_lr,
    "naive_bayes": acc_nb,
    "better": better,
    "test_rows": sorted(int(i) for i in test_idx),
}

with open(f"{HERE}/result.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test set size:", len(test_idx))
