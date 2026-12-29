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
DATA = os.path.join(HERE, "data.csv")
OUT = os.path.join(HERE, "result.json")
SEED = 42

df = pd.read_csv(DATA)
y = (df["disease"].astype(str).str.strip().str.lower() == "yes").astype(int)
X = df.drop(columns=["disease"]).apply(pd.to_numeric, errors="coerce")

# Row numbers: the DataFrame index is 0 for the first data row after the header.
idx = pd.Series(range(len(df)), index=df.index)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)
test_rows = sorted(int(i) for i in X_test.index)

logreg = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=5000),
)
nb = make_pipeline(
    SimpleImputer(strategy="median"),
    GaussianNB(),
)

logreg.fit(X_train, y_train)
nb.fit(X_train, y_train)
acc_lr = float(logreg.score(X_test, y_test))
acc_nb = float(nb.score(X_test, y_test))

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
    "test_rows": test_rows,
}

with open(OUT, "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("n_rows:", len(df), "n_test:", len(test_rows), "missing cells:", int(X.isna().sum().sum()))
