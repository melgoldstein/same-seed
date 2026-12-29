"""Compare logistic regression and naive Bayes at predicting heart disease."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 1396465752  # drawn once from the operating system (secrets.randbits(32))

# Columns whose numbers are category codes (or yes/no flags), not quantities.
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]
NUMERIC = [c for c in X.columns if c not in CATEGORICAL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# Missing values are filled, and scaling is learned, from the training rows only.

# Logistic regression: scaled quantities and one-hot categories.
logistic = make_pipeline(
    ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")),
         CATEGORICAL),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X_train, y_train)

# Naive Bayes: Gaussian for the quantities, categorical for the categories.
# (Gaussian naive Bayes on one-hot columns breaks when a column is constant in a class.)
gaussian = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
gaussian.fit(X_train[NUMERIC], y_train)

categories = [sorted(X[c].dropna().unique()) for c in CATEGORICAL]
categorical = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OrdinalEncoder(categories=categories),
    CategoricalNB(min_categories=[len(values) for values in categories]),
)
categorical.fit(X_train[CATEGORICAL], y_train)

# Features are independent given the class, so the log probabilities add;
# both parts include the class prior, so one copy of it is subtracted.
log_prior = np.log(y_train.value_counts(normalize=True).sort_index().to_numpy())
scores = (gaussian.predict_log_proba(X_test[NUMERIC])
          + categorical.predict_log_proba(X_test[CATEGORICAL])
          - log_prior)

predictions = {
    "logistic_regression": logistic.predict(X_test),
    "naive_bayes": gaussian.classes_[scores.argmax(axis=1)],
}
correct = {name: int((p == y_test).sum()) for name, p in predictions.items()}
accuracy = {name: n / len(y_test) for name, n in correct.items()}
lr, nb = correct["logistic_regression"], correct["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print("correct:", correct, "of", len(y_test))
print("accuracy:", accuracy, "better:", better)
