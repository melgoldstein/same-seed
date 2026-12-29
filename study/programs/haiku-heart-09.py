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
SEED = 42

df = pd.read_csv(os.path.join(HERE, "data.csv"))
X = df.drop(columns=["disease"])
y = df["disease"].str.strip().str.lower()

# Row numbers: the RangeIndex of df, where row 0 is the first data row after the header.
idx_train, idx_test = train_test_split(
    df.index.to_numpy(), test_size=0.25, random_state=SEED
)
idx_test = sorted(int(i) for i in idx_test)
idx_train = sorted(int(i) for i in idx_train)

X_train, X_test = X.loc[idx_train], X.loc[idx_test]
y_train, y_test = y.loc[idx_train], y.loc[idx_test]

# Six rows have missing values (vessels, thal). Median imputation is fitted on the
# training rows only, so no information leaks from the test set.
logreg = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)
logreg.fit(X_train, y_train)
acc_lr = float((logreg.predict(X_test) == y_test).mean())

nb = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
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
    "test_rows": idx_test,
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
