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

SEED = 3447463616  # drawn once from the operating system (secrets.randbits(32))

NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate",
           "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]

data = pd.read_csv("data.csv")
X = data[NUMERIC + CATEGORICAL]
y = data["disease"]
train, test = train_test_split(np.arange(len(data)), test_size=0.25,
                               random_state=SEED)

# Missing values (vessels, thal) are filled using the training rows only.
logistic = make_pipeline(
    ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")),
         CATEGORICAL),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X.iloc[train], y.iloc[train])

# Naive Bayes: Gaussian for the numeric columns, categorical for the coded ones.
num_imputer = SimpleImputer(strategy="median").fit(X[NUMERIC].iloc[train])
cat_imputer = SimpleImputer(strategy="most_frequent").fit(
    X[CATEGORICAL].iloc[train])
# The list of possible codes comes from the whole column; no labels are used.
encoder = OrdinalEncoder().fit(X[CATEGORICAL].dropna())


def numeric(rows):
    return num_imputer.transform(X[NUMERIC].iloc[rows])


def categorical(rows):
    filled = pd.DataFrame(cat_imputer.transform(X[CATEGORICAL].iloc[rows]),
                          columns=CATEGORICAL)
    return encoder.transform(filled).astype(int)


gaussian = GaussianNB().fit(numeric(train), y.iloc[train])
discrete = CategoricalNB(
    min_categories=[len(c) for c in encoder.categories_]
).fit(categorical(train), y.iloc[train])

# Each part includes the class prior, so subtract it once.
scores = (gaussian.predict_log_proba(numeric(test))
          + discrete.predict_log_proba(categorical(test))
          - np.log(gaussian.class_prior_))
bayes_prediction = gaussian.classes_[scores.argmax(axis=1)]

accuracy_lr = float((logistic.predict(X.iloc[test]) == y.iloc[test]).mean())
accuracy_nb = float((bayes_prediction == y.iloc[test]).mean())
if np.isclose(accuracy_lr, accuracy_nb):
    better = "equal"
else:
    better = "logistic_regression" if accuracy_lr > accuracy_nb else "naive_bayes"

result = {
    "logistic_regression": accuracy_lr,
    "naive_bayes": accuracy_nb,
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}),
      len(test))
