import json
import os

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42

df = pd.read_csv(os.path.join(HERE, "data.csv"))
y = df["risk"].map({"good": 1, "bad": 0}).values
X = df.drop(columns=["risk"])

cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
num_cols = [c for c in X.columns if c not in cat_cols]

idx = np.arange(len(df))
idx_train, idx_test = train_test_split(idx, test_size=0.25, random_state=SEED, stratify=y)
X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
y_train, y_test = y[idx_train], y[idx_test]

# Logistic regression: one-hot categoricals + standardized numerics (fit on training rows only)
lr = make_pipeline(
    ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ]),
    LogisticRegression(max_iter=5000),
)
lr.fit(X_train, y_train)
acc_lr = float(lr.score(X_test, y_test))

# Naive Bayes: categorical NB. Category labels are coded over the whole file (no labels used),
# numerics are cut into 5 quantile bins whose edges come from the training rows only.
Z = np.zeros((len(df), len(X.columns)), dtype=int)
for j, c in enumerate(cat_cols):
    Z[:, j] = OrdinalEncoder().fit_transform(X[[c]]).ravel().astype(int)
disc = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
disc.fit(X_train[num_cols])
Z[:, len(cat_cols):] = disc.transform(X[num_cols]).astype(int)
Z_train, Z_test = Z[idx_train], Z[idx_test]

nb = CategoricalNB(alpha=1.0)
nb.fit(Z_train, y_train)
acc_nb = float(nb.score(Z_test, y_test))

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
print("logistic_regression:", acc_lr)
print("naive_bayes:", acc_nb)
print("better:", better)
print("test rows:", len(result["test_rows"]))
