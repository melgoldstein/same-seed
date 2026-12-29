import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

HERE = Path(__file__).resolve().parent
SEED = 42

df = pd.read_csv(HERE / "data.csv")
y = df["passed"].str.strip().str.lower().map({"yes": 1, "no": 0}).values
X = df.drop(columns=["passed"])

cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
num_cols = [c for c in X.columns if c not in cat_cols]

idx = np.arange(len(df))
idx_train, idx_test = train_test_split(idx, test_size=0.25, random_state=SEED, stratify=y)

def make_pre(scale):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", num, num_cols),
    ])

logreg = make_pipeline(make_pre(scale=True), LogisticRegression(max_iter=5000))
nb = make_pipeline(make_pre(scale=False), GaussianNB())

logreg.fit(X.iloc[idx_train], y[idx_train])
nb.fit(X.iloc[idx_train], y[idx_train])

acc_lr = float(accuracy_score(y[idx_test], logreg.predict(X.iloc[idx_test])))
acc_nb = float(accuracy_score(y[idx_test], nb.predict(X.iloc[idx_test])))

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

(HERE / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(result["test_rows"]))
