"""Compare logistic regression and naive Bayes on data.csv; write result.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
HERE = Path(__file__).resolve().parent


def predict_logistic(X_train, y_train, X_test, num, cat):
    model = make_pipeline(
        make_column_transformer(
            (StandardScaler(), num),
            (OneHotEncoder(handle_unknown="ignore"), cat),
        ),
        LogisticRegression(max_iter=5000),
    )
    return model.fit(X_train, y_train).predict(X_test)


def predict_naive_bayes(X_train, y_train, X_test, num, cat, levels):
    """Gaussian likelihood for numeric columns, categorical for coded ones."""
    def codes(X):
        return np.column_stack(
            [pd.Categorical(X[c], categories=levels[c]).codes for c in cat])

    gauss = GaussianNB().fit(X_train[num], y_train)
    categ = CategoricalNB(min_categories=[len(levels[c]) for c in cat])
    categ.fit(codes(X_train), y_train)
    # Both parts include the class prior, so subtract it once.
    score = (gauss.predict_joint_log_proba(X_test[num])
             + categ.predict_joint_log_proba(codes(X_test))
             - categ.class_log_prior_)
    return categ.classes_[score.argmax(axis=1)]


def compare(data, seed):
    X, y = data.drop(columns="risk"), data["risk"]
    num = list(X.select_dtypes("number"))
    cat = [c for c in X if c not in num]
    levels = {c: sorted(X[c].unique()) for c in cat}  # code lists only
    train, test = train_test_split(
        np.arange(len(data)), test_size=0.25, random_state=seed)
    args = X.iloc[train], y.iloc[train], X.iloc[test], num, cat
    lr = accuracy_score(y.iloc[test], predict_logistic(*args))
    nb = accuracy_score(y.iloc[test], predict_naive_bayes(*args, levels))
    return lr, nb, test


def main():
    lr, nb, test = compare(pd.read_csv(HERE / "data.csv"), SEED)
    better = ("equal" if lr == nb
              else "logistic_regression" if lr > nb else "naive_bayes")
    result = {
        "logistic_regression": float(lr),
        "naive_bayes": float(nb),
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(f"logistic regression {lr:.3f}, naive Bayes {nb:.3f}, better: {better}")


if __name__ == "__main__":
    main()
