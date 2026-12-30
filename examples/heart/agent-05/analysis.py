"""Compare logistic regression and naive Bayes at predicting heart disease."""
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

train, test = train_test_split(data.index, test_size=0.25, random_state=SEED)

# These columns are category codes, not quantities.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]


def build(model):
    # Missing values (vessels, thal) are filled using the training rows only.
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         categorical),
    ])
    return make_pipeline(prepare, model)


models = {"logistic_regression": LogisticRegression(max_iter=1000), "naive_bayes": GaussianNB()}
result = {}
for name, model in models.items():
    fitted = build(model).fit(X.loc[train], y.loc[train])
    result[name] = float(fitted.score(X.loc[test], y.loc[test]))

lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"
result["test_rows"] = sorted(int(i) for i in test)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print({k: v for k, v in result.items() if k != "test_rows"}, len(test))
