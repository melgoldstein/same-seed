"""Compare logistic regression and naive Bayes on data.csv (credit risk)."""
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


def load():
    data = pd.read_csv("data.csv")
    return data.drop(columns="risk"), data["risk"].to_numpy()


def compare(X, y, seed):
    """Return (logistic accuracy, naive Bayes accuracy, test row numbers)."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    num = X.select_dtypes("number").columns
    cat = X.columns.difference(num, sort=False)

    # Logistic regression: scaled numbers, one-hot categories.
    logistic = make_pipeline(
        make_column_transformer(
            (StandardScaler(), num), (OneHotEncoder(handle_unknown="ignore"), cat)
        ),
        LogisticRegression(max_iter=1000),
    ).fit(X.iloc[train], y[train])
    logistic_pred = logistic.predict(X.iloc[test])

    # Naive Bayes: Gaussian for numbers, categorical for codes. The two
    # log posteriors are added; the class prior is in both, so subtract it once.
    codes = X[cat].apply(lambda c: c.astype("category").cat.codes).to_numpy()
    levels = codes.max(axis=0) + 1
    gauss = GaussianNB().fit(X[num].iloc[train], y[train])
    categ = CategoricalNB(min_categories=levels).fit(codes[train], y[train])
    score = (
        gauss.predict_log_proba(X[num].iloc[test])
        + categ.predict_log_proba(codes[test])
        - np.log(gauss.class_prior_)
    )
    bayes_pred = gauss.classes_[score.argmax(axis=1)]

    return (
        float(np.mean(logistic_pred == y[test])),
        float(np.mean(bayes_pred == y[test])),
        test,
    )


if __name__ == "__main__":
    lr, nb, test = compare(*load(), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {
        "logistic_regression": lr,
        "naive_bayes": nb,
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic_regression {lr:.3f}  naive_bayes {nb:.3f}  better: {better}")
