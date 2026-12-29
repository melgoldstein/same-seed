import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))

X = df.drop(columns=["disease"]).values.astype(float)
y = (df["disease"].str.strip().str.lower() == "yes").astype(int).values
row_ids = np.arange(len(df))

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, row_ids, test_size=0.25, random_state=42
)

# The file contains missing values; impute with training-set medians (fit inside the pipeline).
lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
lr.fit(X_train, y_train)
acc_lr = accuracy_score(y_test, lr.predict(X_test))

nb = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
nb.fit(X_train, y_train)
acc_nb = accuracy_score(y_test, nb.predict(X_test))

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
    "test_rows": sorted(int(i) for i in idx_test),
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(result["test_rows"]))
