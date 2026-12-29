import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data.csv")
OUT = os.path.join(HERE, "result.json")

df = pd.read_csv(DATA)
X = df.drop(columns=["species"])
y = df["species"]

# Row numbers: 0-based index of data rows (first row after header is row 0).
row_ids = list(range(len(df)))

X_train, X_test, y_train, y_test, _, test_idx = train_test_split(
    X, y, row_ids, test_size=0.25, random_state=42
)

logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train, y_train)
acc_lr = accuracy_score(y_test, logreg.predict(X_test))

nb = GaussianNB()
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
    "test_rows": sorted(int(i) for i in test_idx),
}

with open(OUT, "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
