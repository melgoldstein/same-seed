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

SEED = 0  # fixed before looking at any result
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "vessels", "thal"]


def accuracies(X, y, train, test):
    """Fit both models on the train rows only; return their test accuracies."""
    X_tr, X_te, y_tr, y_te = X.iloc[train], X.iloc[test], y[train], y[test]

    # The few missing values (vessels, thal) get the training set's most common value.
    imputer = SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
    X_tr, X_te = imputer.fit_transform(X_tr), imputer.transform(X_te)

    lr = make_pipeline(
        make_column_transformer(
            (StandardScaler(), NUMERIC),
            (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)),
        LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)

    # Naive Bayes: Gaussian for numeric columns, frequency tables for categorical ones.
    # Codes are 0..7, so min_categories=8 covers levels absent from the training set.
    gnb = GaussianNB().fit(X_tr[NUMERIC], y_tr)
    cnb = CategoricalNB(min_categories=8).fit(X_tr[CATEGORICAL].astype(int), y_tr)
    # Each log posterior includes the class prior, so subtract it once.
    score = (gnb.predict_log_proba(X_te[NUMERIC])
             + cnb.predict_log_proba(X_te[CATEGORICAL].astype(int))
             - cnb.class_log_prior_)
    nb_pred = gnb.classes_[np.argmax(score, axis=1)]

    return float(np.mean(lr.predict(X_te) == y_te)), float(np.mean(nb_pred == y_te))


def main():
    data = pd.read_csv("data.csv")
    X, y = data.drop(columns="disease"), data["disease"].to_numpy()
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)
    lr, nb = accuracies(X, y, train, test)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": lr, "naive_bayes": nb, "better": better,
              "test_rows": sorted(int(i) for i in test)}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(lr, nb, better, len(test))


if __name__ == "__main__":
    main()
