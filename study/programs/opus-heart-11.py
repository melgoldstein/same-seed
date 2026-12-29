"""Compare logistic regression and naive Bayes on data.csv; writes result.json."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0  # fixed in advance, not tuned
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]


def logistic_accuracy(X_tr, y_tr, X_te, y_te):
    model = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            (make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ),
        LogisticRegression(max_iter=1000),
    )
    return float(model.fit(X_tr, y_tr).score(X_te, y_te))


def naive_bayes_accuracy(X_tr, y_tr, X_te, y_te, n_categories):
    """Gaussian likelihood for numeric columns, categorical for the rest."""
    num = SimpleImputer(strategy="median").fit(X_tr[NUMERIC])
    cat = SimpleImputer(strategy="most_frequent").fit(X_tr[CATEGORICAL])
    g = GaussianNB().fit(num.transform(X_tr[NUMERIC]), y_tr)
    c = CategoricalNB(min_categories=n_categories).fit(
        cat.transform(X_tr[CATEGORICAL]).astype(int), y_tr)
    # Both log posteriors contain the class prior, so subtract it once.
    score = (g.predict_joint_log_proba(num.transform(X_te[NUMERIC]))
             + c.predict_joint_log_proba(cat.transform(X_te[CATEGORICAL]).astype(int))
             - np.log(g.class_prior_))
    return float(np.mean(g.classes_[score.argmax(axis=1)] == y_te))


def compare(data, seed):
    X, y = data[NUMERIC + CATEGORICAL], data["disease"].to_numpy()
    n_categories = (X[CATEGORICAL].max().astype(int) + 1).to_numpy()
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    split = X.iloc[train], y[train], X.iloc[test], y[test]
    return logistic_accuracy(*split), naive_bayes_accuracy(*split, n_categories), test


if __name__ == "__main__":
    lr, nb, test = compare(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": lr, "naive_bayes": nb, "better": better,
              "test_rows": sorted(int(i) for i in test)}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(lr, nb, better, len(test))
