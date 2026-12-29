"""Compare logistic regression and naive Bayes on the credit data (data.csv -> result.json)."""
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
SEED = 0  # fixed before looking at any result


def logistic_predict(train, y_train, test, num, cat):
    model = make_pipeline(
        make_column_transformer(
            (StandardScaler(), num),
            (OneHotEncoder(handle_unknown="ignore"), cat),
        ),
        LogisticRegression(max_iter=5000),
    )
    return model.fit(train, y_train).predict(test)


def naive_bayes_predict(train, y_train, test, num, cat):
    """Gaussian likelihood for numeric columns, categorical likelihood for codes."""
    gauss = GaussianNB().fit(train[num], y_train)
    categ = CategoricalNB(min_categories=[train[c].cat.categories.size for c in cat])
    train_codes = train[cat].apply(lambda s: s.cat.codes)
    test_codes = test[cat].apply(lambda s: s.cat.codes)
    categ.fit(train_codes, y_train)
    # Each joint log-likelihood includes the class prior, so subtract it once.
    score = (
        gauss.predict_joint_log_proba(test[num])
        + categ.predict_joint_log_proba(test_codes)
        - categ.class_log_prior_
    )
    return gauss.classes_[np.argmax(score, axis=1)]


def compare(data, seed):
    X, y = data.drop(columns="risk"), data["risk"]
    num = list(X.select_dtypes("number").columns)
    cat = [c for c in X.columns if c not in num]
    X[cat] = X[cat].astype("category")
    train, test = train_test_split(np.arange(len(X)), test_size=0.25, random_state=seed)
    args = X.iloc[train], y.iloc[train], X.iloc[test], num, cat
    truth = y.iloc[test].to_numpy()
    lr = float(np.mean(logistic_predict(*args) == truth))
    nb = float(np.mean(naive_bayes_predict(*args) == truth))
    return lr, nb, test


if __name__ == "__main__":
    lr, nb, test = compare(pd.read_csv(HERE / "data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {
        "logistic_regression": lr,
        "naive_bayes": nb,
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(f"logistic regression {lr:.3f}, naive Bayes {nb:.3f}, better: {better}")
