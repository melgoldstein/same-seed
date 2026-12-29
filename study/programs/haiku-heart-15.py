import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RANDOM_STATE = 42

df = pd.read_csv(HERE / "data.csv")
X = df.drop(columns=["disease"]).astype(float)
y = df["disease"].str.strip().str.lower()

# Hold out a random quarter of the rows; row numbers are 0-based positions.
row_ids = np.arange(len(df))
train_idx, test_idx = train_test_split(
    row_ids, test_size=0.25, random_state=RANDOM_STATE, shuffle=True
)
test_idx = np.sort(test_idx)
train_idx = np.sort(train_idx)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

# A few cells (vessels, thal) are missing; impute with the training-set median
# inside each pipeline so nothing from the test rows leaks into training.
logreg = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)
logreg.fit(X_train, y_train)
acc_lr = accuracy_score(y_test, logreg.predict(X_test))

nb = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
nb.fit(X_train, y_train)
acc_nb = accuracy_score(y_test, nb.predict(X_test))

acc_lr = round(float(acc_lr), 4)
acc_nb = round(float(acc_nb), 4)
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
    "test_rows": [int(i) for i in test_idx],
}

with open(HERE / "result.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(result["test_rows"]))
