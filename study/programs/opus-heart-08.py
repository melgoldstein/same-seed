"""Compare logistic regression and naive Bayes on data.csv; write result.json."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina",
               "slope", "thal"]


def evaluate(df, seed):
    """Return (logistic accuracy, naive Bayes accuracy, test row numbers)."""
    X, y = df[NUMERIC + CATEGORICAL], (df["disease"] == "yes").to_numpy().astype(int)
    train, test = train_test_split(np.arange(len(df)), test_size=0.25, random_state=seed)
    Xtr, Xte, ytr, yte = X.iloc[train], X.iloc[test], y[train], y[test]

    # All imputation, scaling and encoding is fitted on the training rows only.
    logistic = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            (make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore")), CATEGORICAL)),
        LogisticRegression(max_iter=1000))
    acc_lr = logistic.fit(Xtr, ytr).score(Xte, yte)

    # Naive Bayes: Gaussian likelihood for numeric columns, categorical for the
    # rest. Features are independent given the class, so the log posteriors add up
    # (up to a per-row constant), minus the class prior, which is counted twice.
    num = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
    levels = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]
    enc = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OrdinalEncoder(categories=levels))
    cat = CategoricalNB(min_categories=[len(v) for v in levels])
    num.fit(Xtr[NUMERIC], ytr)
    cat.fit(enc.fit_transform(Xtr[CATEGORICAL]), ytr)
    score = (num.predict_log_proba(Xte[NUMERIC])
             + cat.predict_log_proba(enc.transform(Xte[CATEGORICAL]))
             - cat.class_log_prior_)
    acc_nb = np.mean(score.argmax(axis=1) == yte)
    return float(acc_lr), float(acc_nb), sorted(int(i) for i in test)


if __name__ == "__main__":
    lr, nb, rows = evaluate(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    with open("result.json", "w") as f:
        json.dump({"logistic_regression": lr, "naive_bayes": nb, "better": better,
                   "test_rows": rows}, f, indent=2)
    print(lr, nb, better, len(rows))
