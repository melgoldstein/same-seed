"""Compare logistic regression and naive Bayes at predicting `passed`."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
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
number_columns = X.select_dtypes(include="number").columns.tolist()

models = {
    "logistic_regression": LogisticRegression(max_iter=5000),
    "naive_bayes": GaussianNB(),
}

accuracy = {}
for name, model in models.items():
    # Both models get the same inputs; encoding and scaling are fit on training rows only.
    prepare = ColumnTransformer(
        [
            ("text", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), text_columns),
            ("number", StandardScaler(), number_columns),
        ],
        sparse_threshold=0,
    )
    pipeline = make_pipeline(prepare, model).fit(X_train, y_train)
    accuracy[name] = float(pipeline.score(X_test, y_test))

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(accuracy, "better:", better, "test rows:", len(X_test))
