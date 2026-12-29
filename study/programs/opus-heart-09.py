"""Compare logistic regression and naive Bayes on data.csv (heart disease)."""
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
# Possible codes are listed so that one missing from the training rows is still valid.
CODES = {"sex": [0, 1], "chest_pain": [1, 2, 3, 4], "fasting_sugar": [0, 1],
         "resting_ecg": [0, 1, 2], "exercise_angina": [0, 1], "slope": [1, 2, 3],
         "thal": [3, 6, 7]}
CATEGORICAL = list(CODES)


class MixedNB(ClassifierMixin, BaseEstimator):
    """Naive Bayes: Gaussian for the numeric columns, categorical for the codes."""

    def fit(self, X, y):
        self.num_ = SimpleImputer(strategy="median").fit(X[NUMERIC])
        self.cat_ = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OrdinalEncoder(categories=list(CODES.values())),
        ).fit(X[CATEGORICAL])
        self.gauss_ = GaussianNB().fit(self.num_.transform(X[NUMERIC]), y)
        self.categ_ = CategoricalNB(min_categories=[len(c) for c in CODES.values()]).fit(
            self.cat_.transform(X[CATEGORICAL]), y)
        self.classes_ = self.gauss_.classes_
        return self

    def predict(self, X):
        # Both parts include the class prior, so subtract it once.
        score = (self.gauss_.predict_joint_log_proba(self.num_.transform(X[NUMERIC]))
                 + self.categ_.predict_joint_log_proba(self.cat_.transform(X[CATEGORICAL]))
                 - np.log(self.gauss_.class_prior_))
        return self.classes_[np.argmax(score, axis=1)]


def make_models():
    logistic = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            (make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(categories=list(CODES.values()))), CATEGORICAL),
        ),
        LogisticRegression(max_iter=1000),
    )
    return {"logistic_regression": logistic, "naive_bayes": MixedNB()}


def count_correct(X, y, seed):
    """Split at random, fit on 3/4, return correct test predictions and test rows."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    correct = {name: int((m.fit(X.iloc[train], y[train]).predict(X.iloc[test]) == y[test]).sum())
               for name, m in make_models().items()}
    return correct, test


def main():
    data = pd.read_csv("data.csv")
    X, y = data.drop(columns="disease"), data["disease"].to_numpy(dtype=object)
    correct, test = count_correct(X, y, SEED)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": "equal" if lr == nb else
                  "logistic_regression" if lr > nb else "naive_bayes",
        "test_rows": sorted(int(i) for i in test),
    }
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(correct, "correct of", len(test), "->", result["better"])


if __name__ == "__main__":
    main()
