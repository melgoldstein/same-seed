"""Compare logistic regression and naive Bayes on one random 25% hold-out."""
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

SEED = 42
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina",
               "slope", "thal"]


def fit_predict_lr(X_train, y_train, X_test):
    """Scaled numeric and one-hot categorical columns; imputation learned on training rows."""
    prep = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    )
    model = make_pipeline(prep, LogisticRegression(max_iter=1000))
    return model.fit(X_train, y_train).predict(X_test)


def fit_predict_nb(X_train, y_train, X_test, n_categories):
    """Gaussian likelihood for numeric columns, categorical likelihood for the others."""
    num = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder(categories=n_categories),
                        CategoricalNB(min_categories=[len(c) for c in n_categories]))
    num.fit(X_train[NUMERIC], y_train)
    cat.fit(X_train[CATEGORICAL], y_train)
    # Both parts include the class prior, so subtract it once.
    score = (num.predict_log_proba(X_test[NUMERIC]) + cat.predict_log_proba(X_test[CATEGORICAL])
             - np.log(num[-1].class_prior_))
    return num.classes_[score.argmax(axis=1)]


def evaluate(df, seed):
    X, y = df.drop(columns="disease"), df["disease"]
    train, test = train_test_split(np.arange(len(df)), test_size=0.25, random_state=seed)
    levels = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]  # possible codes only
    args = X.iloc[train], y.iloc[train], X.iloc[test]
    truth = y.iloc[test].to_numpy()
    lr = float((fit_predict_lr(*args) == truth).mean())
    nb = float((fit_predict_nb(*args, levels) == truth).mean())
    return lr, nb, test


if __name__ == "__main__":
    lr, nb, test = evaluate(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": lr, "naive_bayes": nb, "better": better,
              "test_rows": sorted(int(i) for i in test)}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic regression {lr:.3f}, naive Bayes {nb:.3f}, better: {better}, n_test={len(test)}")
