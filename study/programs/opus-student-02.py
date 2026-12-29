"""Logistic regression vs naive Bayes for predicting `passed` in data.csv."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0


def evaluate(df, seed):
    """Return (logistic accuracy, naive Bayes accuracy, test row numbers)."""
    X, y = df.drop(columns="passed"), df["passed"]
    num = X.select_dtypes("number").columns
    cat = X.columns.difference(num, sort=False)
    train, test = train_test_split(np.arange(len(df)), test_size=0.25, random_state=seed)
    y_train, y_test = y.iloc[train], y.iloc[test].to_numpy()

    # Logistic regression: scaled numbers, one-hot text columns.
    logistic = make_pipeline(
        make_column_transformer(
            (StandardScaler(), num),
            (OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat),
        ),
        LogisticRegression(max_iter=5000),
    ).fit(X.iloc[train], y_train)
    acc_lr = np.mean(logistic.predict(X.iloc[test]) == y_test)

    # Naive Bayes: Gaussian likelihood for numbers, categorical for text columns.
    # The two log posteriors add up; the class prior is in both, so subtract it once.
    codes = X[cat].apply(lambda c: c.astype("category").cat.codes)
    gauss = GaussianNB().fit(X[num].iloc[train], y_train)
    categ = CategoricalNB(min_categories=(codes.max() + 1).to_numpy()).fit(
        codes.iloc[train], y_train
    )
    score = (
        gauss.predict_joint_log_proba(X[num].iloc[test])
        + categ.predict_joint_log_proba(codes.iloc[test])
        - categ.class_log_prior_
    )
    acc_nb = np.mean(gauss.classes_[np.argmax(score, axis=1)] == y_test)
    return float(acc_lr), float(acc_nb), sorted(int(i) for i in test)


if __name__ == "__main__":
    lr, nb, rows = evaluate(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": lr, "naive_bayes": nb, "better": better, "test_rows": rows}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic regression {lr:.4f}, naive Bayes {nb:.4f}, better: {better}")
