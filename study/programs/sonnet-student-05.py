"""Compare logistic regression and naive Bayes at predicting `passed`."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0


class MixedNaiveBayes:
    """Gaussian likelihood for numeric columns, categorical for text columns."""

    def __init__(self, numeric, categorical):
        self.numeric, self.categorical = numeric, categorical

    def fit(self, X, y):
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        codes = self.encoder.fit_transform(X[self.categorical]).astype(int)
        sizes = [len(c) for c in self.encoder.categories_]
        self.cat = CategoricalNB(min_categories=sizes).fit(codes, y)
        self.num = GaussianNB().fit(X[self.numeric], y)
        return self

    def predict(self, X):
        codes = self.encoder.transform(X[self.categorical]).astype(int)
        if (codes < 0).any():
            raise ValueError("test set has a category not seen in training")
        # Each part includes the class prior once, so subtract one copy.
        joint = (self.num.predict_joint_log_proba(X[self.numeric])
                 + self.cat.predict_joint_log_proba(codes)
                 - np.log(self.cat.class_count_ / self.cat.class_count_.sum()))
        return self.num.classes_[joint.argmax(axis=1)]


def main():
    data = pd.read_csv("data.csv")
    X, y = data.drop(columns="passed"), data["passed"]
    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)

    logistic = make_pipeline(
        ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), categorical),
        ]),
        LogisticRegression(max_iter=5000),
    )
    models = {"logistic_regression": logistic,
              "naive_bayes": MixedNaiveBayes(numeric, categorical)}

    correct = {}
    for name, model in models.items():
        model.fit(X.iloc[train], y.iloc[train])
        correct[name] = int((model.predict(X.iloc[test]) == y.iloc[test].to_numpy()).sum())

    result = {name: n / len(test) for name, n in correct.items()}
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    result["better"] = ("logistic_regression" if lr > nb
                        else "naive_bayes" if nb > lr else "equal")
    result["test_rows"] = sorted(int(i) for i in test)
    with open("result.json", "w") as f:
        json.dump(result, f)

    print({k: v for k, v in result.items() if k != "test_rows"})
    print("correct:", correct, "of", len(test))
    print("always 'yes':", (y.iloc[test] == "yes").mean())


if __name__ == "__main__":
    main()
