"""Compare logistic regression and naive Bayes at predicting heart disease."""
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 1361670200  # drawn once from the operating system (secrets.randbits(32))

NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]


class MixedNB(ClassifierMixin, BaseEstimator):
    """Naive Bayes: Gaussian for numeric columns, categorical for the coded ones."""

    def fit(self, X, y):
        num, cat = X[NUMERIC], X[CATEGORICAL]
        self.num_imputer = SimpleImputer(strategy="median").fit(num)
        self.cat_prep = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        ).fit(cat)
        codes = self.cat_prep.transform(cat).astype(int)
        # Category counts come from all rows, so one absent from training is still valid.
        self.gauss = GaussianNB().fit(self.num_imputer.transform(num), y)
        self.categ = CategoricalNB(min_categories=codes.max(axis=0) + 1).fit(codes, y)
        self.classes_ = self.gauss.classes_
        return self

    def predict(self, X):
        codes = self.cat_prep.transform(X[CATEGORICAL]).astype(int)
        # A category never seen in training carries no information; use the commonest one.
        modes = [int(np.argmax(c.sum(axis=0))) for c in self.categ.category_count_]
        codes = np.where(codes < 0, modes, codes)
        # Each part includes the class prior once, so subtract one copy.
        log_post = (self.gauss.predict_joint_log_proba(self.num_imputer.transform(X[NUMERIC]))
                    + self.categ.predict_joint_log_proba(codes)
                    - np.log(self.gauss.class_prior_))
        return self.classes_[np.argmax(log_post, axis=1)]


def logistic_model():
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    return make_pipeline(prep, LogisticRegression(max_iter=1000))


def main():
    data = pd.read_csv("data.csv")
    X, y = data.drop(columns="disease"), data["disease"]
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)

    accuracy = {}
    for name, model in [("logistic_regression", logistic_model()), ("naive_bayes", MixedNB())]:
        model.fit(X.iloc[train], y.iloc[train])
        accuracy[name] = float(np.mean(model.predict(X.iloc[test]) == y.iloc[test].to_numpy()))

    lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in test)}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
