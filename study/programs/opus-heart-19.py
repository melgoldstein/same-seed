"""Compare logistic regression and naive Bayes on data.csv (one random 75/25 split)."""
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

SEED = 0
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]


def logistic_accuracy(X_train, y_train, X_test, y_test):
    # Imputation and scaling are learned from the training rows only.
    model = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            (make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ),
        LogisticRegression(max_iter=1000),
    )
    return float(model.fit(X_train, y_train).score(X_test, y_test))


def naive_bayes_accuracy(X_train, y_train, X_test, y_test, n_categories):
    # Gaussian likelihoods for numeric columns, smoothed frequencies for categorical ones.
    num = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
    cat = SimpleImputer(strategy="most_frequent").fit(X_train[CATEGORICAL])
    gnb = GaussianNB().fit(num.transform(X_train[NUMERIC]), y_train)
    cnb = CategoricalNB(min_categories=n_categories).fit(
        cat.transform(X_train[CATEGORICAL]).astype(int), y_train)
    # Each part includes the class prior, so subtract it once.
    score = (gnb.predict_joint_log_proba(num.transform(X_test[NUMERIC]))
             + cnb.predict_joint_log_proba(cat.transform(X_test[CATEGORICAL]).astype(int))
             - np.log(gnb.class_prior_))
    return float(np.mean(gnb.classes_[score.argmax(axis=1)] == y_test))


def compare(data, seed):
    X = data.drop(columns="disease")
    y = data["disease"].to_numpy()
    n_categories = X[CATEGORICAL].max().astype(int).to_numpy() + 1
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    split = X.iloc[train], y[train], X.iloc[test], y[test]
    lr = logistic_accuracy(*split)
    nb = naive_bayes_accuracy(*split, n_categories)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    return {"logistic_regression": lr, "naive_bayes": nb, "better": better,
            "test_rows": sorted(int(i) for i in test)}


if __name__ == "__main__":
    result = compare(pd.read_csv("data.csv"), SEED)
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print({k: v for k, v in result.items() if k != "test_rows"}, len(result["test_rows"]))
