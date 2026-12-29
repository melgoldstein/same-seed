import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42

df = pd.read_csv(os.path.join(HERE, "data.csv"))
y = (df["passed"].astype(str).str.strip().str.lower() == "yes").astype(int)
X = df.drop(columns=["passed"])

num_cols = list(X.select_dtypes(include=["number", "bool"]).columns)
cat_cols = [c for c in X.columns if c not in num_cols]

idx = np.arange(len(df))
train_idx, test_idx = train_test_split(idx, test_size=0.25, random_state=SEED, stratify=y)
test_idx = np.sort(test_idx)
train_idx = np.sort(train_idx)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]


def make_pre(scale):
    transformers = [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)]
    if scale:
        transformers.append(("num", StandardScaler(), num_cols))
    else:
        transformers.append(("num", "passthrough", num_cols))
    return ColumnTransformer(transformers)


logreg = make_pipeline(make_pre(scale=True), LogisticRegression(max_iter=5000))
# Naive Bayes: one-hot categories (as 0/1 features) with Gaussian NB on numerics is a
# reasonable mixed-type choice; CategoricalNB would need integer codes for numerics.
nb = make_pipeline(make_pre(scale=False), GaussianNB())

logreg.fit(X_train, y_train)
nb.fit(X_train, y_train)

acc_lr = float(logreg.score(X_test, y_test))
acc_nb = float(nb.score(X_test, y_test))

if abs(acc_lr - acc_nb) < 1e-12:
    better = "equal"
elif acc_lr > acc_nb:
    better = "logistic_regression"
else:
    better = "naive_bayes"

result = {
    "logistic_regression": acc_lr,
    "naive_bayes": acc_nb,
    "better": better,
    "test_rows": [int(i) for i in test_idx],
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test_rows count:", len(test_idx))
