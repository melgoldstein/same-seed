"""Logistic regression vs naive Bayes for predicting `passed` in data.csv."""
import json

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0

data = pd.read_csv("data.csv")  # default index: first row after the header is 0
X = data.drop(columns="passed")
y = data["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

text_columns = X.select_dtypes(exclude="number").columns.tolist()

models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}

accuracy = {}
for name, model in models.items():
    # Encoding and scaling are fitted on the training rows only.
    prepare = make_column_transformer(
        (OneHotEncoder(drop="if_binary", handle_unknown="ignore"), text_columns),
        remainder=StandardScaler(),
        sparse_threshold=0,
    )
    pipeline = make_pipeline(prepare, model).fit(X_train, y_train)
    accuracy[name] = float(pipeline.score(X_test, y_test))

if accuracy["logistic_regression"] > accuracy["naive_bayes"]:
    better = "logistic_regression"
elif accuracy["naive_bayes"] > accuracy["logistic_regression"]:
    better = "naive_bayes"
else:
    better = "equal"

result = {**accuracy, "better": better, "test_rows": sorted(X_test.index.tolist())}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(accuracy, "better:", better, "test rows:", len(X_test))
