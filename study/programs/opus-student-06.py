"""Compare logistic regression and naive Bayes at predicting `passed` in data.csv."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0


def predict_logistic(X_train, y_train, X_test, num, cat):
    model = make_pipeline(
        make_column_transformer(
            (StandardScaler(), num),
            (OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat),
        ),
        LogisticRegression(max_iter=5000),
    )
    return model.fit(X_train, y_train).predict(X_test)


def predict_naive_bayes(X_train, y_train, X_test, num, cat):
    """Gaussian likelihood for numeric columns, categorical for text columns."""
    # The encoder only lists the category names; it learns nothing about the target.
    enc = OrdinalEncoder().fit(pd.concat([X_train, X_test])[cat])
    n_cat = [len(c) for c in enc.categories_]
    gnb = GaussianNB().fit(X_train[num], y_train)
    cnb = CategoricalNB(min_categories=n_cat).fit(enc.transform(X_train[cat]), y_train)
    # Each part includes the class prior, so subtract it once.
    score = (
        gnb.predict_log_proba(X_test[num])
        + cnb.predict_log_proba(enc.transform(X_test[cat]))
        - np.log(gnb.class_prior_)
    )
    return gnb.classes_[score.argmax(axis=1)]


def evaluate(df, seed):
    X, y = df.drop(columns="passed"), df["passed"]
    num = list(X.select_dtypes(include="number").columns)
    cat = [c for c in X.columns if c not in num]
    train, test = train_test_split(np.arange(len(df)), test_size=0.25, random_state=seed)
    args = (X.iloc[train], y.iloc[train], X.iloc[test], num, cat)
    truth = y.iloc[test].to_numpy()
    lr = float((predict_logistic(*args) == truth).mean())
    nb = float((predict_naive_bayes(*args) == truth).mean())
    return lr, nb, test


if __name__ == "__main__":
    lr, nb, test = evaluate(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {
        "logistic_regression": lr,
        "naive_bayes": nb,
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic regression {lr:.4f}, naive Bayes {nb:.4f}, better: {better}")
