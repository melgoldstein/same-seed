import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

df = pd.read_csv("data.csv")
y = df["passed"].str.strip().str.lower().map({"yes": 1, "no": 0})
X = pd.get_dummies(df.drop(columns=["passed"]), drop_first=True).astype(float)

idx = np.arange(len(df))
idx_train, idx_test = train_test_split(idx, test_size=0.25, random_state=42, stratify=y)
idx_train = np.sort(idx_train)
idx_test = np.sort(idx_test)

X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]

lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
lr.fit(X_train, y_train)
acc_lr = float(accuracy_score(y_test, lr.predict(X_test)))

nb = GaussianNB()
nb.fit(X_train, y_train)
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
    "test_rows": [int(i) for i in idx_test],
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))
print("rows:", len(df), "train:", len(idx_train), "test:", len(idx_test))
