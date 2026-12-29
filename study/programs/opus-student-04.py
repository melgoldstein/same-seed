"""Compare logistic regression and naive Bayes at predicting `passed`."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0
HERE = Path(__file__).resolve().parent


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
    gauss = GaussianNB().fit(X_train[num], y_train)
    # Category lists come from the training rows; code 0 is kept for unseen ones.
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    codes = enc.fit_transform(X_train[cat]) + 1
    n_codes = [len(c) + 1 for c in enc.categories_]
    categ = CategoricalNB(min_categories=n_codes).fit(codes, y_train)
    # Both joint log-likelihoods contain the class prior, so remove one copy.
    joint = (
        gauss.predict_joint_log_proba(X_test[num])
        + categ.predict_joint_log_proba(enc.transform(X_test[cat]) + 1)
        - categ.class_log_prior_
    )
    return gauss.classes_[np.argmax(joint, axis=1)]


def evaluate(data, seed):
    X, y = data.drop(columns="passed"), data["passed"]
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    args = (X.iloc[train], y.iloc[train], X.iloc[test], num, cat)
    truth = y.iloc[test].to_numpy()
    lr = float(np.mean(predict_logistic(*args) == truth))
    nb = float(np.mean(predict_naive_bayes(*args) == truth))
    return lr, nb, test


def main():
    lr, nb, test = evaluate(pd.read_csv(HERE / "data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {
        "logistic_regression": lr,
        "naive_bayes": nb,
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
