"""Compare logistic regression and naive Bayes on predicting heart disease."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 3751306138  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")  # the index is the row number, first data row = 0
X = data.drop(columns="disease")
y = data["disease"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# Codes that name categories are one-hot encoded; the rest are scaled.
# Missing values are filled using the training rows only.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]
prepare = ColumnTransformer(
    [
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), categorical),
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler()
        ), numeric),
    ]
)

models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}
result = {}
for name, model in models.items():
    fitted = make_pipeline(prepare, model).fit(X_train, y_train)
    result[name] = float(fitted.score(X_test, y_test))

lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = (
    "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"
)
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}))
print("test rows:", len(result["test_rows"]))
