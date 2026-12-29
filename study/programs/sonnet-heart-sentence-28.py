import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 2546159885  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X, y = data.drop(columns="disease"), data["disease"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

# Category codes are one-hot encoded; the other columns are standardized.
# Missing values are filled using the training rows only.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]
prepare = ColumnTransformer([
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
])

models = {"logistic_regression": LogisticRegression(max_iter=1000), "naive_bayes": GaussianNB()}
result = {}
for name, model in models.items():
    fitted = make_pipeline(prepare, model).fit(X_train, y_train)
    result[name] = float(fitted.score(X_test, y_test))

lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(lr, nb, result["better"], len(result["test_rows"]))
