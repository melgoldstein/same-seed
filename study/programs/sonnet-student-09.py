import json

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0

data = pd.read_csv("data.csv")
X = data.drop(columns="passed")
y = data["passed"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

text = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
numbers = [c for c in X.columns if c not in text]

models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}
result = {}
for name, model in models.items():
    prepare = make_column_transformer(
        (OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), text),
        (StandardScaler(), numbers),
    )
    pipeline = make_pipeline(prepare, model).fit(X_train, y_train)
    result[name] = float(pipeline.score(X_test, y_test))

a, b = result["logistic_regression"], result["naive_bayes"]
result["better"] = "equal" if a == b else "logistic_regression" if a > b else "naive_bayes"
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f)

print({k: v for k, v in result.items() if k != "test_rows"}, len(result["test_rows"]))
print("share of 'yes' in test set:", (y_test == "yes").mean())
