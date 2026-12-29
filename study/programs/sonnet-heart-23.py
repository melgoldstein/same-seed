"""Compare logistic regression and naive Bayes on predicting heart disease."""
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

SEED = 42
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]

data = pd.read_csv("data.csv")  # default index: first row after the header is 0
X, y = data[NUMERIC + CATEGORICAL], data["disease"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

# Logistic regression: fill gaps from the training rows, scale numbers, one-hot the codes.
logistic = make_pipeline(
    ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X_train, y_train)
logistic_accuracy = float((logistic.predict(X_test) == y_test).mean())

# Naive Bayes: Gaussian for the numbers, categorical for the codes.
num_imputer = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
cat_imputer = SimpleImputer(strategy="most_frequent").fit(X_train[CATEGORICAL])
# Category lists come from the column values only (no labels), so none is unseen.
encoder = OrdinalEncoder().fit(cat_imputer.transform(X[CATEGORICAL]))
n_categories = [len(c) for c in encoder.categories_]


def numbers(frame):
    return num_imputer.transform(frame[NUMERIC])


def codes(frame):
    return encoder.transform(cat_imputer.transform(frame[CATEGORICAL])).astype(int)


gaussian = GaussianNB().fit(numbers(X_train), y_train)
categorical = CategoricalNB(min_categories=n_categories).fit(codes(X_train), y_train)
# Add the two log posteriors and remove the class prior, which both include.
scores = (gaussian.predict_log_proba(numbers(X_test))
          + categorical.predict_log_proba(codes(X_test))
          - np.log(gaussian.class_prior_))
bayes_accuracy = float((gaussian.classes_[scores.argmax(axis=1)] == y_test).mean())

if logistic_accuracy > bayes_accuracy:
    better = "logistic_regression"
elif bayes_accuracy > logistic_accuracy:
    better = "naive_bayes"
else:
    better = "equal"

result = {
    "logistic_regression": logistic_accuracy,
    "naive_bayes": bayes_accuracy,
    "better": better,
    "test_rows": sorted(int(i) for i in X_test.index),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print({k: v for k, v in result.items() if k != "test_rows"}, "test size:", len(X_test))
