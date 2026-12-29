"""Compare logistic regression and naive Bayes for predicting credit risk."""
import json

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0


class MixedNB(ClassifierMixin, BaseEstimator):
    """Naive Bayes: categorical likelihoods for text columns, Gaussian for numeric."""

    def __init__(self, categorical, numeric):
        self.categorical = categorical
        self.numeric = numeric

    def fit(self, X, y):
        # Category lists come from the whole column set seen in training;
        # an unseen test category is ignored via a smoothed extra slot.
        self.encoder_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        codes = self.encoder_.fit_transform(X[self.categorical]).astype(int) + 1
        sizes = [len(c) + 1 for c in self.encoder_.categories_]
        self.cat_ = CategoricalNB(min_categories=sizes).fit(codes, y)
        self.num_ = GaussianNB().fit(X[self.numeric], y)
        self.classes_ = self.cat_.classes_
        return self

    def predict(self, X):
        codes = self.encoder_.transform(X[self.categorical]).astype(int) + 1
        # Each model includes the class prior, so subtract it once.
        score = (self.cat_.predict_log_proba(codes)
                 + self.num_.predict_log_proba(X[self.numeric])
                 - np.log(self.num_.class_prior_))
        return self.classes_[score.argmax(axis=1)]


data = pd.read_csv("data.csv")
X, y = data.drop(columns="risk"), data["risk"]
numeric = X.select_dtypes("number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED)

models = {
    "logistic_regression": make_pipeline(
        ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numeric),
        ]),
        LogisticRegression(max_iter=5000),
    ),
    "naive_bayes": MixedNB(categorical, numeric),
}

result = {name: float((m.fit(X_train, y_train).predict(X_test) == y_test).mean())
          for name, m in models.items()}
lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = ("equal" if lr == nb else
                    "logistic_regression" if lr > nb else "naive_bayes")
result["test_rows"] = sorted(int(i) for i in X_test.index)

with open("result.json", "w") as f:
    json.dump(result, f)

print({k: v for k, v in result.items() if k != "test_rows"})
print("always predicting 'good':", float((y_test == "good").mean()))
