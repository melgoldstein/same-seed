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

df = pd.read_csv(os.path.join(HERE, "data.csv"), na_values=["?"])
X = df.drop(columns=["disease"])
y = df["disease"].str.strip().str.lower()

# Keep all rows so the row numbers in test_rows match the file (0 = first data row).
row_ids = list(range(len(df)))
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, row_ids, test_size=0.25, random_state=SEED, stratify=None
)

def make_model(clf):
    # Missing values (6 cells) are imputed with training-set medians inside the pipeline.
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)

logreg = make_model(LogisticRegression(max_iter=1000))
nb = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())

logreg.fit(X_train, y_train)
nb.fit(X_train, y_train)

acc_lr = float((logreg.predict(X_test) == y_test).mean())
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
    "test_rows": sorted(int(i) for i in idx_test),
}

with open(os.path.join(HERE, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
