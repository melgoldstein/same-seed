"""Compare logistic regression and naive Bayes for predicting heart disease."""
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

SEED = 1083815815  # drawn once from the operating system (secrets.randbits(32))

NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina", "slope", "thal"]

data = pd.read_csv("data.csv")
X = data[NUMERIC + CATEGORICAL]
y = data["disease"]
train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)

# Missing values (vessels, thal) are filled using the training rows only.
# Logistic regression: standardised numbers, one-hot encoded categories.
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

# Naive Bayes: Gaussian for the numbers, categorical for the categories.
numbers = SimpleImputer(strategy="median").fit(X.iloc[train][NUMERIC])
# Category codes are listed from all rows so a level absent from training is still valid.
levels = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]
categories = make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OrdinalEncoder(categories=levels)).fit(X[CATEGORICAL].iloc[train])

gaussian = GaussianNB().fit(numbers.transform(X.iloc[train][NUMERIC]), y.iloc[train])
categorical = CategoricalNB(min_categories=[len(v) for v in levels]).fit(
    categories.transform(X.iloc[train][CATEGORICAL]), y.iloc[train])

# Each part includes the class prior, so subtract it once.
score = (gaussian.predict_log_proba(numbers.transform(X.iloc[test][NUMERIC]))
         + categorical.predict_log_proba(categories.transform(X.iloc[test][CATEGORICAL]))
         - np.log(gaussian.class_prior_))
bayes_accuracy = float((gaussian.classes_[score.argmax(axis=1)] == y.iloc[test]).mean())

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
    json.dump(result, f)
print({k: v for k, v in result.items() if k != "test_rows"}, "test size:", len(test))
