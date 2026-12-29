"""Compare logistic regression and naive Bayes on data.csv (one random 25% hold-out)."""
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


def count_correct(X, y, train, test):
    """Fit both models on the train rows; return correct test predictions (lr, nb)."""
    # Missing values (vessels, thal) are filled with the training set's most common value.
    imputer = SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
    X_train = imputer.fit_transform(X.iloc[train])
    X_test = imputer.transform(X.iloc[test])
    y_train, y_test = y[train], y[test]

    lr = make_pipeline(
        ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]),
        LogisticRegression(max_iter=1000),
    ).fit(X_train, y_train)

    # Naive Bayes: Gaussian likelihood for numeric columns, categorical for the rest.
    # Features are independent given the class, so log joints add; the prior is in
    # both parts and is therefore subtracted once.
    n_categories = X[CATEGORICAL].max().astype(int).to_numpy() + 1
    gnb = GaussianNB().fit(X_train[NUMERIC], y_train)
    cnb = CategoricalNB(min_categories=n_categories).fit(X_train[CATEGORICAL].astype(int), y_train)
    log_joint = (gnb.predict_joint_log_proba(X_test[NUMERIC])
                 + cnb.predict_joint_log_proba(X_test[CATEGORICAL].astype(int))
                 - np.log(gnb.class_prior_))
    nb_pred = gnb.classes_[log_joint.argmax(axis=1)]

    return int((lr.predict(X_test) == y_test).sum()), int((nb_pred == y_test).sum())


def main():
    data = pd.read_csv("data.csv")
    X, y = data[NUMERIC + CATEGORICAL], data["disease"].to_numpy()
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)
    lr, nb = count_correct(X, y, train, test)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic regression {lr}/{len(test)}, naive Bayes {nb}/{len(test)}: {better}")


if __name__ == "__main__":
    main()
