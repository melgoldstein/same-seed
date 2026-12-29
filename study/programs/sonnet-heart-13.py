"""Compare logistic regression and naive Bayes on data.csv (heart disease)."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

train_rows, test_rows = train_test_split(data.index, test_size=0.25, random_state=SEED)

# Codes for these columns are categories, not quantities.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]


def build(model):
    # Missing values are filled from the training rows only.
    prepare = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), categorical),
        ],
        sparse_threshold=0,
    )
    return make_pipeline(prepare, model)


accuracy = {}
for name, model in [("logistic_regression", LogisticRegression(max_iter=1000)),
                    ("naive_bayes", GaussianNB())]:
    fitted = build(model).fit(X.loc[train_rows], y.loc[train_rows])
    accuracy[name] = float(fitted.score(X.loc[test_rows], y.loc[test_rows]))

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in test_rows)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(accuracy, better, f"test n={len(test_rows)}")
