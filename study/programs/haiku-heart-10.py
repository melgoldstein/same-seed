import json
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data.csv")
OUT = os.path.join(HERE, "result.json")
SEED = 42

df = pd.read_csv(DATA, na_values=["?"])
df = df.dropna().reset_index(drop=True)  # rows with missing values are dropped
X = df.drop(columns=["disease"])
y = (df["disease"].str.strip().str.lower() == "yes").astype(int)

idx = pd.Series(range(len(df)))
train_idx, test_idx = train_test_split(
    idx, test_size=0.25, random_state=SEED, stratify=y
)

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
logreg.fit(X_train, y_train)
acc_lr = float((logreg.predict(X_test) == y_test).mean())

nb = GaussianNB()
nb.fit(X_train, y_train)
acc_nb = float((nb.predict(X_test) == y_test).mean())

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
    "test_rows": sorted(int(i) for i in test_idx),
}

with open(OUT, "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
