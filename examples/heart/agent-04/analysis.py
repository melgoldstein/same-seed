"""Compare logistic regression and naive Bayes on data.csv; write result.json."""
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

SEED = 42
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]

data = pd.read_csv("data.csv")
X = data[NUMERIC + CATEGORICAL]
y = data["disease"]
train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)

# Missing values (vessels, thal) are filled from the training rows only.
logistic = make_pipeline(
    ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X.iloc[train], y.iloc[train])
logistic_accuracy = float((logistic.predict(X.iloc[test]) == y.iloc[test]).mean())

# Naive Bayes: Gaussian likelihood for numeric columns, categorical for the codes.
num_imputer = SimpleImputer(strategy="median").fit(X.iloc[train][NUMERIC])
cat_imputer = SimpleImputer(strategy="most_frequent").fit(X.iloc[train][CATEGORICAL])
# The list of category codes comes from all rows (no labels involved).
codes = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]


def numeric(rows):
    return num_imputer.transform(X.iloc[rows][NUMERIC])


def categorical(rows):
    filled = cat_imputer.transform(X.iloc[rows][CATEGORICAL])
    return np.column_stack([np.searchsorted(k, filled[:, i]) for i, k in enumerate(codes)])


gaussian = GaussianNB().fit(numeric(train), y.iloc[train])
discrete = CategoricalNB(min_categories=[len(k) for k in codes]).fit(categorical(train), y.iloc[train])
# Each part includes the class prior, so subtract it once.
score = (gaussian.predict_log_proba(numeric(test))
         + discrete.predict_log_proba(categorical(test))
         - np.log(gaussian.class_prior_))
bayes_prediction = gaussian.classes_[score.argmax(axis=1)]
bayes_accuracy = float((bayes_prediction == y.iloc[test]).mean())

if np.isclose(logistic_accuracy, bayes_accuracy):
    better = "equal"
else:
    better = "logistic_regression" if logistic_accuracy > bayes_accuracy else "naive_bayes"

result = {
    "logistic_regression": logistic_accuracy,
    "naive_bayes": bayes_accuracy,
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(logistic_accuracy, bayes_accuracy, better, len(test))
