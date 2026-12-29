"""Compare logistic regression and naive Bayes on a random quarter of data.csv."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 3775819733  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# Missing values (vessels, thal) are filled with the training set's most common value.
# Logistic regression: one-hot encode the multi-level codes, standardize the rest.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]
logistic = make_pipeline(
    ColumnTransformer([
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), categorical),
        ("num", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              StandardScaler()), numeric),
    ]),
    LogisticRegression(max_iter=1000),
)
# Gaussian naive Bayes on the columns as coded in the file.
bayes = make_pipeline(SimpleImputer(strategy="most_frequent"), GaussianNB())

accuracy = {}
for name, model in [("logistic_regression", logistic), ("naive_bayes", bayes)]:
    model.fit(X_train, y_train)
    accuracy[name] = float(model.score(X_test, y_test))
    print(f"{name}: {accuracy[name]:.4f} "
          f"({round(accuracy[name] * len(y_test))} of {len(y_test)})")

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

with open("result.json", "w") as f:
    json.dump({**accuracy, "better": better,
               "test_rows": sorted(int(i) for i in X_test.index)}, f, indent=2)
