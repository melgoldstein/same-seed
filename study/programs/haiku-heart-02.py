import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "data.csv"))

# Six rows have missing values (vessels/thal). Drop them, keeping the
# original row numbers (0-based, after the header) so test_rows refers to data.csv.
df["row"] = np.arange(len(df))
df = df.dropna().reset_index(drop=True)

X = df.drop(columns=["disease", "row"]).values.astype(float)
y = (df["disease"].str.strip().str.lower() == "yes").astype(int).values
row_ids = df["row"].values

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, row_ids, test_size=0.25, random_state=42, stratify=y
)

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
logreg.fit(X_train, y_train)
acc_lr = float(logreg.score(X_test, y_test))

nb = make_pipeline(StandardScaler(), GaussianNB())
nb.fit(X_train, y_train)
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
    "test_rows": sorted(int(i) for i in idx_test),
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(result["test_rows"]))
