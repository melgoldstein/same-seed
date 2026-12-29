"""Compare logistic regression and naive Bayes at predicting `passed`."""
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


def count_correct(X, y, train, test):
    """Fit both models on train; return per-row correctness on test."""
    cat = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X if c not in cat]
    Xtr, Xte, ytr, yte = X.iloc[train], X.iloc[test], y[train], y[test]

    logreg = make_pipeline(
        make_column_transformer(
            (StandardScaler(), num),
            (OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat)),
        LogisticRegression(max_iter=5000)).fit(Xtr, ytr)

    # Naive Bayes for mixed data: Gaussian likelihood for numeric columns,
    # categorical likelihood for text columns. Both parts include the class
    # prior, so it is subtracted once.
    enc = OrdinalEncoder().fit(X[cat])  # only lists the category names
    gnb = GaussianNB().fit(Xtr[num], ytr)
    cnb = CategoricalNB(min_categories=[len(c) for c in enc.categories_]).fit(
        enc.transform(Xtr[cat]), ytr)
    score = (gnb.predict_joint_log_proba(Xte[num])
             + cnb.predict_joint_log_proba(enc.transform(Xte[cat]))
             - np.log(gnb.class_prior_))
    nb_pred = gnb.classes_[score.argmax(axis=1)]
    return logreg.predict(Xte) == yte, nb_pred == yte


def main():
    df = pd.read_csv("data.csv")
    X, y = df.drop(columns="passed"), df["passed"].to_numpy()
    train, test = train_test_split(np.arange(len(df)), test_size=0.25,
                                   random_state=SEED)
    lr, nb = count_correct(X, y, train, test)
    better = ("equal" if lr.sum() == nb.sum() else
              "logistic_regression" if lr.sum() > nb.sum() else "naive_bayes")
    with open("result.json", "w") as f:
        json.dump({"logistic_regression": float(lr.mean()),
                   "naive_bayes": float(nb.mean()),
                   "better": better,
                   "test_rows": sorted(int(i) for i in test)}, f, indent=2)
    print(f"LR {lr.sum()}/{len(test)}, NB {nb.sum()}/{len(test)}, better: {better}")


if __name__ == "__main__":
    main()
