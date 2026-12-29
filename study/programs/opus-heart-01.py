"""Compare logistic regression and naive Bayes on data.csv (one random 75/25 split)."""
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

SEED = 0
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression"]
# Number codes for categories; "vessels" is a count from 0 to 3.
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "vessels", "thal"]


def logistic_regression(train, test):
    model = make_pipeline(
        ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ]),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(train, train["disease"]).predict(test)


def naive_bayes(train, test):
    """Gaussian likelihood for numeric columns, frequency tables for categories."""
    y = train["disease"]
    gaussian = GaussianNB().fit(train[NUMERIC], y)
    imputer = SimpleImputer(strategy="most_frequent").fit(train[CATEGORICAL])
    # Codes are small non-negative integers (at most 7), so they can be used directly.
    categorical = CategoricalNB(min_categories=8).fit(
        imputer.transform(train[CATEGORICAL]).astype(int), y)
    # Both parts include the class prior, so take it out once.
    score = (gaussian.predict_joint_log_proba(test[NUMERIC])
             + categorical.predict_joint_log_proba(
                 imputer.transform(test[CATEGORICAL]).astype(int))
             - np.log(gaussian.class_prior_))
    return gaussian.classes_[score.argmax(axis=1)]


def compare(data, seed):
    train, test = train_test_split(data, test_size=0.25, random_state=seed)
    lr = int((logistic_regression(train, test) == test["disease"]).sum())
    nb = int((naive_bayes(train, test) == test["disease"]).sum())
    return lr, nb, test.index


if __name__ == "__main__":
    lr, nb, rows = compare(pd.read_csv("data.csv"), SEED)
    result = {
        "logistic_regression": lr / len(rows),
        "naive_bayes": nb / len(rows),
        "better": "equal" if lr == nb else
                  "logistic_regression" if lr > nb else "naive_bayes",
        "test_rows": sorted(int(i) for i in rows),
    }
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"test rows: {len(rows)}, correct: logistic regression {lr}, naive Bayes {nb}")
