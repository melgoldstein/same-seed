"""Logistic regression vs naive Bayes for heart disease, on one random 25% test set."""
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
# The possible codes of each categorical column (a rare code may be absent from training).
CODES = {"sex": [0, 1], "chest_pain": [1, 2, 3, 4], "fasting_sugar": [0, 1],
         "resting_ecg": [0, 1, 2], "exercise_angina": [0, 1], "slope": [1, 2, 3],
         "thal": [3, 6, 7]}
CATEGORICAL = list(CODES)


def fit_logistic(X, y):
    # Missing values are filled with statistics of the training rows only.
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(categories=list(CODES.values()))), CATEGORICAL),
    ])
    return make_pipeline(prep, LogisticRegression(max_iter=1000)).fit(X, y)


class MixedNB:
    """Naive Bayes: Gaussian for numeric columns, category frequencies for the others."""

    def fit(self, X, y):
        self.num = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
        self.cat = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OrdinalEncoder(categories=list(CODES.values())),
            CategoricalNB(min_categories=[len(v) for v in CODES.values()]))
        self.num.fit(X[NUMERIC], y)
        self.cat.fit(X[CATEGORICAL], y)
        self.classes_ = self.cat.classes_
        self.log_prior = np.log([np.mean(y == c) for c in self.classes_])
        return self

    def predict(self, X):
        # Each part includes the class prior, so subtract it once.
        score = (self.num.predict_log_proba(X[NUMERIC])
                 + self.cat.predict_log_proba(X[CATEGORICAL]) - self.log_prior)
        return self.classes_[score.argmax(axis=1)]


def evaluate(data, seed):
    train, test = train_test_split(data, test_size=0.25, random_state=seed)
    models = {"logistic_regression": fit_logistic(train, train["disease"]),
              "naive_bayes": MixedNB().fit(train, train["disease"])}
    acc = {k: float(np.mean(m.predict(test) == test["disease"])) for k, m in models.items()}
    return acc, sorted(int(i) for i in test.index)


def main():
    acc, rows = evaluate(pd.read_csv("data.csv"), SEED)
    lr, nb = acc["logistic_regression"], acc["naive_bayes"]
    better = "equal" if lr == nb else max(acc, key=acc.get)
    with open("result.json", "w") as f:
        json.dump({**acc, "better": better, "test_rows": rows}, f, indent=2)
    print(acc, better, len(rows))


if __name__ == "__main__":
    main()
