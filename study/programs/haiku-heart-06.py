import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

SEED = 42
df = pd.read_csv("data.csv")
X = df.drop(columns=["disease"]).values.astype(float)
y = df["disease"].str.strip().str.lower().values

idx = np.arange(len(df))
X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
    X, y, idx, test_size=0.25, random_state=SEED)

# Median imputation is fitted on the training rows only (no test-set leakage).
lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                   LogisticRegression(max_iter=5000))
lr.fit(X_tr, y_tr)
acc_lr = accuracy_score(y_te, lr.predict(X_te))

nb = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), GaussianNB())
nb.fit(X_tr, y_tr)
acc_nb = accuracy_score(y_te, nb.predict(X_te))

if acc_lr > acc_nb:
    better = "logistic_regression"
elif acc_nb > acc_lr:
    better = "naive_bayes"
else:
    better = "equal"

result = {
    "logistic_regression": float(acc_lr),
    "naive_bayes": float(acc_nb),
    "better": better,
    "test_rows": sorted(int(i) for i in idx_te),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))
