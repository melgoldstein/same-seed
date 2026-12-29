"""Compare logistic regression and naive Bayes on data.csv (heart disease)."""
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
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate",
           "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]


def fit_logistic(X, y):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")),
         CATEGORICAL),
    ])
    return make_pipeline(prep, LogisticRegression(max_iter=1000)).fit(X, y)


class MixedNB:
    """Naive Bayes: Gaussian for numeric, categorical for coded columns."""

    def fit(self, X, y):
        self.num_imp = SimpleImputer(strategy="median").fit(X[NUMERIC])
        self.cat_imp = SimpleImputer(strategy="most_frequent").fit(X[CATEGORICAL])
        self.gauss = GaussianNB().fit(self.num_imp.transform(X[NUMERIC]), y)
        # Codes are small integers (thal goes up to 7), known in advance.
        self.cat = CategoricalNB(min_categories=8).fit(
            self.cat_imp.transform(X[CATEGORICAL]).astype(int), y)
        self.classes_ = self.gauss.classes_
        return self

    def predict(self, X):
        # Both parts include the class prior, so subtract it once.
        score = (
            self.gauss.predict_joint_log_proba(self.num_imp.transform(X[NUMERIC]))
            + self.cat.predict_joint_log_proba(
                self.cat_imp.transform(X[CATEGORICAL]).astype(int))
            - np.log(self.gauss.class_prior_))
        return self.classes_[score.argmax(axis=1)]


def evaluate(df, seed):
    X, y = df[NUMERIC + CATEGORICAL], df["disease"].to_numpy()
    train, test = train_test_split(np.arange(len(df)), test_size=0.25,
                                   random_state=seed)
    correct = [m.predict(X.iloc[test]) == y[test] for m in
               (fit_logistic(X.iloc[train], y[train]),
                MixedNB().fit(X.iloc[train], y[train]))]
    return test, correct[0], correct[1]


def main():
    test, lr, nb = evaluate(pd.read_csv("data.csv"), SEED)
    a, b = int(lr.sum()), int(nb.sum())
    better = ("logistic_regression" if a > b else
              "naive_bayes" if b > a else "equal")
    result = {"logistic_regression": a / len(test),
              "naive_bayes": b / len(test),
              "better": better,
              "test_rows": sorted(int(i) for i in test)}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"n={len(test)} logistic={a} naive_bayes={b} correct -> {better}")


if __name__ == "__main__":
    main()
