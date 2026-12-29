"""Logistic regression vs naive Bayes for predicting heart disease (data.csv -> result.json)."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 1968866260  # drawn once from the operating system (secrets.randbits(32))

NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina", "slope", "thal"]

data = pd.read_csv("data.csv")
X, y = data[NUMERIC + CATEGORICAL], data["disease"]

# A plain random quarter of the rows; the index is the row number (0 = first row after the header).
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

# Missing values (vessels, thal) are filled using the training rows only.
prepare = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL),
])
logistic = make_pipeline(prepare, LogisticRegression(max_iter=1000))
logistic_accuracy = float((logistic.fit(X_train, y_train).predict(X_test) == y_test).mean())

# Naive Bayes: Gaussian for the numeric columns, categorical for the coded ones.
num_imputer = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
cat_imputer = SimpleImputer(strategy="most_frequent").fit(X_train[CATEGORICAL])
# Category codes are taken from all rows (labels not used) so that every test code is known.
levels = [np.sort(data[c].dropna().unique()) for c in CATEGORICAL]


def encode(frame):
    filled = cat_imputer.transform(frame[CATEGORICAL])
    return np.column_stack([np.searchsorted(lv, filled[:, i]) for i, lv in enumerate(levels)])


gaussian = GaussianNB().fit(num_imputer.transform(X_train[NUMERIC]), y_train)
categorical = CategoricalNB(min_categories=[len(lv) for lv in levels]).fit(encode(X_train), y_train)
# Independence: add the two log posteriors and subtract the class prior counted twice.
score = (gaussian.predict_log_proba(num_imputer.transform(X_test[NUMERIC]))
         + categorical.predict_log_proba(encode(X_test))
         - np.log(gaussian.class_prior_))
bayes_accuracy = float((gaussian.classes_[score.argmax(axis=1)] == y_test).mean())

if np.isclose(logistic_accuracy, bayes_accuracy):
    better = "equal"
else:
    better = "logistic_regression" if logistic_accuracy > bayes_accuracy else "naive_bayes"

result = {
    "logistic_regression": logistic_accuracy,
    "naive_bayes": bayes_accuracy,
    "better": better,
    "test_rows": sorted(int(i) for i in X_test.index),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print({k: v for k, v in result.items() if k != "test_rows"}, len(result["test_rows"]))
