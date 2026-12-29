import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))

X = df.iloc[:, :-1].values.astype(float)
y = df.iloc[:, -1]
y = (y.astype(str).str.strip().str.upper().isin(["M", "MALIGNANT", "1"])).astype(int).values

idx = np.arange(len(df))
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, idx, test_size=0.25, random_state=42)

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000))
logreg.fit(X_train, y_train)
acc_lr = float(accuracy_score(y_test, logreg.predict(X_test)))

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
    "test_rows": sorted(int(i) for i in idx_test),
}
with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}), len(result["test_rows"]))
