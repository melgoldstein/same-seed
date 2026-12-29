"""Compare logistic regression and naive Bayes on data.csv (one random 75/25 split)."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]


def fit_predict_logistic(X_train, y_train, X_test):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    model = make_pipeline(prep, LogisticRegression(max_iter=1000))
    return model.fit(X_train, y_train).predict(X_test)


def fit_predict_bayes(X_train, y_train, X_test):
    """Naive Bayes: Gaussian for numeric columns, category frequencies for the others."""
    num = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
    cat = SimpleImputer(strategy="most_frequent").fit(X_train[CATEGORICAL])
    # The category codes are small non-negative integers, as CategoricalNB needs.
    # The number of codes per column is fixed so a rare code missing from training is fine.
    n_codes = [2, 5, 2, 3, 2, 4, 8]
    gnb = GaussianNB().fit(num.transform(X_train[NUMERIC]), y_train)
    cnb = CategoricalNB(min_categories=n_codes).fit(
        cat.transform(X_train[CATEGORICAL]).astype(int), y_train)
    # Both parts include the class prior, so subtract it once.
    score = (gnb.predict_joint_log_proba(num.transform(X_test[NUMERIC]))
             + cnb.predict_joint_log_proba(cat.transform(X_test[CATEGORICAL]).astype(int))
             - np.log(gnb.class_prior_))
    return gnb.classes_[score.argmax(axis=1)]


def evaluate(data, seed):
    X, y = data.drop(columns="disease"), data["disease"]
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    args = X.iloc[train], y.iloc[train], X.iloc[test]
    truth = y.iloc[test].to_numpy()
    lr = float((fit_predict_logistic(*args) == truth).mean())
    nb = float((fit_predict_bayes(*args) == truth).mean())
    return lr, nb, sorted(int(i) for i in test)


if __name__ == "__main__":
    lr, nb, test_rows = evaluate(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": lr, "naive_bayes": nb,
              "better": better, "test_rows": test_rows}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic regression {lr:.3f}, naive Bayes {nb:.3f}, "
          f"better: {better}, test rows: {len(test_rows)}")
