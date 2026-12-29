"""Compare logistic regression and Gaussian naive Bayes on data.csv."""
import json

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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

models = {
    # Scaling is fitted on the training rows only (inside the pipeline).
    "logistic_regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=10000)
    ),
    "naive_bayes": GaussianNB(),
}
accuracy = {
    name: float(model.fit(X_train, y_train).score(X_test, y_test))
    for name, model in models.items()
}

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print({**accuracy, "better": better, "n_test": len(X_test)})
