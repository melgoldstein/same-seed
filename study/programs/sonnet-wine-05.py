import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0

data = pd.read_csv("data.csv")  # default index: first row after the header is 0
X = data.drop(columns="grower")
y = data["grower"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

models = {
    # Scaling is fitted on the training rows only.
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "naive_bayes": GaussianNB(),
}
result = {name: float(m.fit(X_train, y_train).score(X_test, y_test)) for name, m in models.items()}

lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(result, len(result["test_rows"]))
