import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

df = pd.read_csv("data.csv")
X = df.drop(columns=["disease"]).values
y = df["disease"].str.strip().str.lower().values

idx = np.arange(len(df))
train_idx, test_idx = train_test_split(idx, test_size=0.25, random_state=42, stratify=y)
test_idx = np.sort(test_idx)
train_idx = np.setdiff1d(idx, test_idx)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
nb = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
lr.fit(X_train, y_train)
nb.fit(X_train, y_train)

acc_lr = float(accuracy_score(y_test, lr.predict(X_test)))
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
    "test_rows": [int(i) for i in test_idx],
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2), len(test_idx))
