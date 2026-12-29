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
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 2581107268  # drawn once from the operating system (secrets.randbits(32))

NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina", "slope", "thal"]

data = pd.read_csv("data.csv")
X, y = data[NUMERIC + CATEGORICAL], data["disease"]
# A random quarter of the rows is the test set.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

# Missing values (vessels, thal) are filled using the training rows only.
# Logistic regression: scaled numbers, one-hot categories.
logistic = make_pipeline(
    ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X_train, y_train)
logistic_pred = logistic.predict(X_test)

# Naive Bayes: Gaussian for the numeric columns, categorical for the coded ones.
num_imputer = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
cat_imputer = SimpleImputer(strategy="most_frequent").fit(X_train[CATEGORICAL])
# Categories are numbered from all rows' codes (no labels used), so none is unknown at test time.
encoder = OrdinalEncoder().fit(X[CATEGORICAL].dropna())


def numeric(frame):
    return num_imputer.transform(frame[NUMERIC])


def categorical(frame):
    filled = pd.DataFrame(cat_imputer.transform(frame[CATEGORICAL]), columns=CATEGORICAL)
    return encoder.transform(filled).astype(int)


gaussian = GaussianNB().fit(numeric(X_train), y_train)
discrete = CategoricalNB(min_categories=[len(c) for c in encoder.categories_])
discrete.fit(categorical(X_train), y_train)
# Both parts include the class prior, so subtract it once.
score = (gaussian.predict_log_proba(numeric(X_test))
         + discrete.predict_log_proba(categorical(X_test))
         - np.log(gaussian.class_prior_))
bayes_pred = gaussian.classes_[score.argmax(axis=1)]

lr_right = logistic_pred == y_test.to_numpy()
nb_right = bayes_pred == y_test.to_numpy()
lr_acc, nb_acc = float(lr_right.mean()), float(nb_right.mean())
better = ("equal" if lr_right.sum() == nb_right.sum()
          else "logistic_regression" if lr_acc > nb_acc else "naive_bayes")

with open("result.json", "w") as f:
    json.dump({"logistic_regression": lr_acc, "naive_bayes": nb_acc, "better": better,
               "test_rows": sorted(int(i) for i in X_test.index)}, f, indent=2)

print(f"test rows: {len(y_test)}")
print(f"logistic regression: {lr_acc:.4f} ({lr_right.sum()} correct)")
print(f"naive Bayes: {nb_acc:.4f} ({nb_right.sum()} correct)")
print(f"only logistic right: {(lr_right & ~nb_right).sum()}, only naive Bayes right: {(nb_right & ~lr_right).sum()}")
