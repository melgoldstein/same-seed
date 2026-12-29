"""Compare logistic regression and naive Bayes at predicting `passed` in data.csv."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0

data = pd.read_csv("data.csv")
X = data.drop(columns="passed")
y = data["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

categorical = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
numeric = [c for c in X.columns if c not in categorical]

models = {
    "logistic_regression": LogisticRegression(max_iter=5000),
    "naive_bayes": GaussianNB(),
}

result = {}
for name, model in models.items():
    # Fitted on the training rows only, so nothing leaks from the test set.
    prepare = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical),
        ],
        sparse_threshold=0,
    )
    pipeline = make_pipeline(prepare, model).fit(X_train, y_train)
    result[name] = float(pipeline.score(X_test, y_test))

lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = (
    "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
)
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print({k: v for k, v in result.items() if k != "test_rows"})
print("test rows:", len(result["test_rows"]))
print("share of 'yes' in test set (always-yes accuracy):", (y_test == "yes").mean())
