"""Compare logistic regression and Gaussian naive Bayes on data.csv."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0

data = pd.read_csv("data.csv")
X = data.drop(columns="diagnosis")
y = data["diagnosis"]

# Random quarter of the rows as the test set (row 0 = first row after the header).
train_rows, test_rows = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)

models = {
    # Scaling is fitted on the training rows only (inside the pipeline).
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)),
    "naive_bayes": GaussianNB(),
}
accuracy = {}
for name, model in models.items():
    model.fit(X.iloc[train_rows], y.iloc[train_rows])
    accuracy[name] = float(model.score(X.iloc[test_rows], y.iloc[test_rows]))

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in test_rows)}
with open("result.json", "w") as f:
    json.dump(result, f)

print(accuracy, better, len(test_rows))
