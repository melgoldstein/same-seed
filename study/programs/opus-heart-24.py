"""Compare logistic regression and naive Bayes on data.csv; write result.json."""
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


def compare(data, seed):
    """Return (logistic accuracy, naive Bayes accuracy, test row numbers)."""
    X, y = data[NUMERIC + CATEGORICAL], (data["disease"] == "yes").astype(int)
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    X_train, X_test, y_train, y_test = X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]

    # All preprocessing is fitted on the training rows only.
    logistic = make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ]),
        LogisticRegression(max_iter=1000),
    ).fit(X_train, y_train)

    # Naive Bayes: Gaussian likelihoods for numeric columns, category
    # frequencies for categorical ones. Both parts include the class prior,
    # so it is subtracted once.
    num = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
    cat = SimpleImputer(strategy="most_frequent").fit(X_train[CATEGORICAL])
    n_codes = X[CATEGORICAL].max().astype(int).to_numpy() + 1
    gaussian = GaussianNB().fit(num.transform(X_train[NUMERIC]), y_train)
    categorical = CategoricalNB(min_categories=n_codes).fit(
        cat.transform(X_train[CATEGORICAL]).astype(int), y_train)
    score = (gaussian.predict_joint_log_proba(num.transform(X_test[NUMERIC]))
             + categorical.predict_joint_log_proba(cat.transform(X_test[CATEGORICAL]).astype(int))
             - np.log(gaussian.class_prior_))
    nb_pred = score.argmax(axis=1)

    return (float((logistic.predict(X_test) == y_test).mean()),
            float((nb_pred == y_test).mean()), test)


def main():
    lr, nb, test = compare(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": lr, "naive_bayes": nb, "better": better,
              "test_rows": sorted(int(i) for i in test)}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic regression {lr:.3f}, naive Bayes {nb:.3f}, better: {better}")


if __name__ == "__main__":
    main()
