"""Compare logistic regression and naive Bayes on a random quarter of data.csv."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 2783550582  # drawn once from the operating system (secrets.randbits(32))
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]
numeric = [c for c in X.columns if c not in CATEGORICAL]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

models = {"logistic_regression": LogisticRegression(max_iter=1000), "naive_bayes": GaussianNB()}
result = {}
for name, model in models.items():
    # Missing values (vessels, thal) are filled using the training rows only.
    preprocess = ColumnTransformer(
        [
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ],
        sparse_threshold=0,
    )
    pipeline = make_pipeline(preprocess, model).fit(X_train, y_train)
    result[name] = float(pipeline.score(X_test, y_test))

lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}), len(result["test_rows"]))
