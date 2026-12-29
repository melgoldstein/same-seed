"""Compare logistic regression and naive Bayes on data.csv (credit risk)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 0


def accuracies(X, y, train, test):
    """Fit both models on the train rows; return their test accuracies."""
    num = X.select_dtypes("number").columns
    cat = X.columns.difference(num, sort=False)
    X_tr, X_te, y_tr, y_te = X.iloc[train], X.iloc[test], y[train], y[test]

    logreg = make_pipeline(
        make_column_transformer(
            (StandardScaler(), num),
            (OneHotEncoder(handle_unknown="ignore"), cat),
        ),
        LogisticRegression(max_iter=1000),
    ).fit(X_tr, y_tr)

    # Naive Bayes for mixed columns: Gaussian likelihoods for the numbers,
    # smoothed category frequencies for the codes. Each part includes the
    # class prior, so one copy is subtracted from the sum.
    codes = X[cat].apply(lambda c: c.astype("category").cat.codes)
    gauss = GaussianNB().fit(X_tr[num], y_tr)
    categ = CategoricalNB(min_categories=codes.max().to_numpy() + 1)
    categ.fit(codes.iloc[train], y_tr)
    score = (
        gauss.predict_joint_log_proba(X_te[num])
        + categ.predict_joint_log_proba(codes.iloc[test])
        - np.log(gauss.class_prior_)
    )
    nb_pred = gauss.classes_[score.argmax(axis=1)]

    return float(logreg.score(X_te, y_te)), float((nb_pred == y_te).mean())


def main():
    data = pd.read_csv(HERE / "data.csv")
    X, y = data.drop(columns="risk"), data["risk"].to_numpy()
    train, test = train_test_split(
        np.arange(len(data)), test_size=0.25, random_state=SEED
    )
    lr, nb = accuracies(X, y, train, test)
    better = "equal" if lr == nb else (
        "logistic_regression" if lr > nb else "naive_bayes")
    result = {
        "logistic_regression": lr,
        "naive_bayes": nb,
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(lr, nb, better)


if __name__ == "__main__":
    main()
