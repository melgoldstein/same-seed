import json
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))

X = df.drop(columns=["risk"])
y = df["risk"]
numeric = X.select_dtypes(include="number").columns.tolist()
categorical = X.select_dtypes(exclude="number").columns.tolist()

idx = pd.Series(range(len(df)), index=df.index)
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, idx, test_size=0.25, random_state=42
)

def make_prep(scale_numeric):
    num_step = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer([
        ("num", num_step, numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])

# Logistic regression: one-hot categoricals, standardized numerics.
logreg = make_pipeline(make_prep(True), LogisticRegression(max_iter=5000))
logreg.fit(X_train, y_train)
acc_lr = accuracy_score(y_test, logreg.predict(X_test))

# Naive Bayes: Gaussian for numerics, one-hot categoricals (treated as
# independent Gaussian indicator features, as GaussianNB needs numeric input).
nb = make_pipeline(make_prep(False), GaussianNB())
nb.fit(X_train, y_train)
acc_nb = accuracy_score(y_test, nb.predict(X_test))

if acc_lr > acc_nb:
    better = "logistic_regression"
elif acc_nb > acc_lr:
    better = "naive_bayes"
else:
    better = "equal"

result = {
    "logistic_regression": round(float(acc_lr), 4),
    "naive_bayes": round(float(acc_nb), 4),
    "better": better,
    "test_rows": sorted(int(i) for i in idx_test.tolist()),
}
with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(result["test_rows"]))
