import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))

X = df.drop(columns=["disease"])
y = df["disease"].str.strip().str.lower().map({"yes": 1, "no": 0})

# Row numbers are the positions after the header (first data row = 0).
rows = np.arange(len(df))
train_rows, test_rows = train_test_split(rows, test_size=0.25, random_state=42)

X_train, X_test = X.iloc[train_rows], X.iloc[test_rows]
y_train, y_test = y.iloc[train_rows], y.iloc[test_rows]

logreg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=1000))
nb = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())

logreg.fit(X_train, y_train)
nb.fit(X_train, y_train)

acc_lr = float(accuracy_score(y_test, logreg.predict(X_test)))
acc_nb = float(accuracy_score(y_test, nb.predict(X_test)))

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
    "test_rows": [int(r) for r in sorted(test_rows)],
}
with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(result["test_rows"]))
