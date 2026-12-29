import json
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))

X = df.drop(columns=["risk"])
y = df["risk"]

cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]

idx = pd.Series(range(len(df)))
train_idx, test_idx = train_test_split(
    idx, test_size=0.25, random_state=42, stratify=y
)
train_idx = sorted(train_idx.tolist())
test_idx = sorted(test_idx.tolist())

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]


def make_preprocessor(scale_numeric):
    num_step = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", num_step, num_cols),
    ])


logit = make_pipeline(
    make_preprocessor(scale_numeric=True),
    LogisticRegression(max_iter=5000),
)
logit.fit(X_train, y_train)
acc_lr = float((logit.predict(X_test) == y_test).mean())

# Naive Bayes needs dense numeric input; one-hot the categoricals and use
# Gaussian NB on the resulting features.
nb = make_pipeline(
    make_preprocessor(scale_numeric=False),
    GaussianNB(),
)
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
    "test_rows": test_idx,
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
