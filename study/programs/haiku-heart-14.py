import json
import os

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
RANDOM_STATE = 42

df = pd.read_csv(os.path.join(HERE, "data.csv"))
X = df.drop(columns=["disease"])
y = df["disease"].str.strip().str.lower()

# Row numbers: the index of the pandas frame, 0 = first row after the header.
X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
    X, y, df.index.to_numpy(), test_size=0.25, random_state=RANDOM_STATE
)


def make_model(estimator):
    # Imputation and scaling are fitted on the training rows only (inside the pipeline).
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        estimator,
    )


logreg = make_model(LogisticRegression(max_iter=1000))
nb = make_model(GaussianNB())

logreg.fit(X_train, y_train)
nb.fit(X_train, y_train)

acc_lr = float((logreg.predict(X_test) == y_test).mean())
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
    "test_rows": sorted(int(i) for i in test_idx),
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
