"""Compare logistic regression and naive Bayes on data.csv with one random 75/25 split."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina",
               "slope", "thal"]


def logistic_accuracy(X_tr, y_tr, X_te, y_te):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    model = make_pipeline(prep, LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    return float(model.score(X_te, y_te))


def naive_bayes_accuracy(X_tr, y_tr, X_te, y_te, categories):
    """Gaussian likelihood for numeric columns, categorical likelihood for the others."""
    num = SimpleImputer(strategy="median").fit(X_tr[NUMERIC])
    cat = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OrdinalEncoder(categories=categories),
    ).fit(X_tr[CATEGORICAL])
    gnb = GaussianNB().fit(num.transform(X_tr[NUMERIC]), y_tr)
    cnb = CategoricalNB(min_categories=[len(c) for c in categories]).fit(
        cat.transform(X_tr[CATEGORICAL]), y_tr)
    # Each model includes the class prior, so subtract it once.
    score = (gnb.predict_log_proba(num.transform(X_te[NUMERIC]))
             + cnb.predict_log_proba(cat.transform(X_te[CATEGORICAL]))
             - np.log(gnb.class_prior_))
    return float(np.mean(gnb.classes_[score.argmax(axis=1)] == y_te))


def compare(data, seed):
    X, y = data.drop(columns="disease"), data["disease"].to_numpy()
    # The possible codes of each categorical column (no outcome information).
    codes = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    parts = X.iloc[train], y[train], X.iloc[test], y[test]
    return logistic_accuracy(*parts), naive_bayes_accuracy(*parts, codes), test


def main():
    lr, nb, test = compare(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": lr, "naive_bayes": nb, "better": better,
              "test_rows": sorted(int(i) for i in test)}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(lr, nb, better, len(test))


if __name__ == "__main__":
    main()
