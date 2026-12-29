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

# Row numbers: the first data row after the header is row 0.
row_ids = list(range(len(df)))

target = (df["passed"].str.strip().str.lower() == "yes").astype(int)
features = pd.get_dummies(df.drop(columns=["passed"]), drop_first=False).astype(float)

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    features, target, row_ids, test_size=0.25, random_state=42, stratify=target
)

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
logreg.fit(X_train, y_train)
acc_lr = float(logreg.score(X_test, y_test))

nb = GaussianNB()
nb.fit(X_train, y_train)
acc_nb = float(nb.score(X_test, y_test))

if acc_lr > acc_nb:
    better = "logistic_regression"
elif acc_nb > acc_lr:
    better = "naive_bayes"
else:
    better = "equal"

result = {
    "logistic_regression": round(acc_lr, 4),
    "naive_bayes": round(acc_nb, 4),
    "better": better,
    "test_rows": sorted(int(i) for i in idx_test),
}

with open(os.path.join(HERE, "result.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(result["test_rows"]))
