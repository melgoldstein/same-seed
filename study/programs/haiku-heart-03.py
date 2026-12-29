import json
import os

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))
df["disease"] = df["disease"].astype(str).str.strip().str.lower()

X = df.drop(columns=["disease"])
y = (df["disease"] == "yes").astype(int)

idx = pd.Series(range(len(df)))
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, idx, test_size=0.25, random_state=42)

logreg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=1000))
nb = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())

logreg.fit(X_train, y_train)
nb.fit(X_train, y_train)
acc_lr = float((logreg.predict(X_test) == y_test).mean())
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
    "test_rows": sorted(int(i) for i in idx_test.tolist()),
}
with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))
