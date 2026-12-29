import json
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))

X = df.drop(columns=["grower"])
y = df["grower"]
row_ids = df.index.to_numpy()  # row 0 is the first data row after the header

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, row_ids, test_size=0.25, random_state=42
)

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
logreg.fit(X_train, y_train)
acc_lr = float((logreg.predict(X_test) == y_test).mean())

nb = GaussianNB()
nb.fit(X_train, y_train)
acc_nb = float((nb.predict(X_test) == y_test).mean())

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

print(json.dumps(result, indent=2))
