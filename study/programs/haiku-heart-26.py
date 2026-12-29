import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

df = pd.read_csv("data.csv")
X = df.drop(columns=["disease"]).apply(pd.to_numeric, errors="coerce")
y = df["disease"].str.strip().str.lower()
X = X.fillna(X.median())

idx = np.arange(len(df))
X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
    X, y, idx, test_size=0.25, random_state=42, stratify=y)

lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
nb = GaussianNB()
lr.fit(X_tr, y_tr)
nb.fit(X_tr, y_tr)
acc_lr = float(accuracy_score(y_te, lr.predict(X_te)))
acc_nb = float(accuracy_score(y_te, nb.predict(X_te)))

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
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))
