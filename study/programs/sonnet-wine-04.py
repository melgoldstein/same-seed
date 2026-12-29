"""Compare logistic regression and naive Bayes at predicting the grower of a wine."""
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0

data = pd.read_csv("data.csv")  # index: 0 = first row after the header
X = data.drop(columns="grower")
y = data["grower"]

# A random quarter of the rows is held out as the test set.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

models = {
    # Scaling is fitted on the training rows only (inside the pipeline).
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "naive_bayes": GaussianNB(),
}
result = {name: float(m.fit(X_train, y_train).score(X_test, y_test)) for name, m in models.items()}

lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
