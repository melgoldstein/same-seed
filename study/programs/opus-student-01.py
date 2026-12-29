"""Compare logistic regression and naive Bayes at predicting `passed` in data.csv."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0


def predict_logistic(X_train, y_train, X_test, num, cat):
    prep = make_column_transformer(
        (StandardScaler(), num),
        (OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat),
    )
    model = make_pipeline(prep, LogisticRegression(max_iter=5000))
    return model.fit(X_train, y_train).predict(X_test)


def predict_naive_bayes(X_train, y_train, X_test, num, cat):
    """Naive Bayes for mixed data: Gaussian numeric and categorical text columns."""
    # The category lists only fix the coding; no test-set frequencies are used.
    levels = {c: sorted(set(X_train[c]) | set(X_test[c])) for c in cat}

    def codes(X):
        return np.column_stack(
            [pd.Categorical(X[c], categories=levels[c]).codes for c in cat]
        )

    gauss = GaussianNB().fit(X_train[num], y_train)
    categ = CategoricalNB(min_categories=[len(levels[c]) for c in cat])
    categ.fit(codes(X_train), y_train)
    # Both parts include the class prior, so subtract it once.
    score = (
        gauss.predict_joint_log_proba(X_test[num])
        + categ.predict_joint_log_proba(codes(X_test))
        - np.log(gauss.class_prior_)
    )
    return gauss.classes_[score.argmax(axis=1)]


def evaluate(data, seed):
    X, y = data.drop(columns="passed"), data["passed"]
    num = list(X.select_dtypes("number").columns)
    cat = [c for c in X.columns if c not in num]
    train, test = train_test_split(
        np.arange(len(data)), test_size=0.25, random_state=seed
    )
    args = (X.iloc[train], y.iloc[train], X.iloc[test], num, cat)
    lr = accuracy_score(y.iloc[test], predict_logistic(*args))
    nb = accuracy_score(y.iloc[test], predict_naive_bayes(*args))
    return lr, nb, test


def main():
    lr, nb, test = evaluate(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else (
        "logistic_regression" if lr > nb else "naive_bayes"
    )
    result = {
        "logistic_regression": float(lr),
        "naive_bayes": float(nb),
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic regression {lr:.4f}, naive Bayes {nb:.4f}, "
          f"better: {better} ({len(test)} test rows)")


if __name__ == "__main__":
    main()
