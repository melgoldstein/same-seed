"""Compare logistic regression and naive Bayes on a random 25% hold-out of data.csv."""
import json

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 304270885  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

# A few values of vessels and thal are missing: fill them with the training-set mode.
models = {
    "logistic_regression": make_pipeline(
        SimpleImputer(strategy="most_frequent"), StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "naive_bayes": make_pipeline(SimpleImputer(strategy="most_frequent"), GaussianNB()),
}
correct = {
    name: int((model.fit(X_train, y_train).predict(X_test) == y_test).sum())
    for name, model in models.items()
}
result = {name: n / len(y_test) for name, n in correct.items()}
lr, nb = correct["logistic_regression"], correct["naive_bayes"]
result["better"] = "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(correct, len(y_test), {k: v for k, v in result.items() if k != "test_rows"})
