import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

SEED = 42

df = pd.read_csv("data.csv")
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

idx = pd.Series(range(len(df)), index=df.index)
X_train, X_test, y_train, y_test, _, test_idx = train_test_split(
    X, y, idx, test_size=0.25, random_state=SEED
)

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
    "test_rows": sorted(int(i) for i in test_idx.tolist()),
}

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
