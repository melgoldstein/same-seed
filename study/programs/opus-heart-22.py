"""Compare logistic regression and naive Bayes on data.csv (heart disease)."""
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

SEED = 0  # fixed in advance, only for reproducibility
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina", "slope", "thal"]


def logistic_accuracy(X_train, y_train, X_test, y_test):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    model = make_pipeline(prep, LogisticRegression(max_iter=1000))
    return float(model.fit(X_train, y_train).score(X_test, y_test))


def naive_bayes_accuracy(X_train, y_train, X_test, y_test, n_codes):
    """Gaussian likelihood for numeric columns, categorical for the others."""
    num = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
    cat = SimpleImputer(strategy="most_frequent").fit(X_train[CATEGORICAL])
    gauss = GaussianNB().fit(num.transform(X_train[NUMERIC]), y_train)
    categ = CategoricalNB(min_categories=n_codes).fit(
        cat.transform(X_train[CATEGORICAL]).astype(int), y_train)
    # Each part includes the class prior, so subtract it once.
    log_post = (gauss.predict_joint_log_proba(num.transform(X_test[NUMERIC]))
                + categ.predict_joint_log_proba(cat.transform(X_test[CATEGORICAL]).astype(int))
                - np.log(gauss.class_prior_))
    return float((gauss.classes_[log_post.argmax(axis=1)] == y_test).mean())


def compare(data, seed):
    X, y = data.drop(columns="disease"), data["disease"].to_numpy()
    n_codes = X[CATEGORICAL].max().astype(int).to_numpy() + 1  # size of the code range
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    split = X.iloc[train], y[train], X.iloc[test], y[test]
    return logistic_accuracy(*split), naive_bayes_accuracy(*split, n_codes), test


if __name__ == "__main__":
    lr, nb, test = compare(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": lr, "naive_bayes": nb, "better": better,
              "test_rows": sorted(int(i) for i in test)}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(lr, nb, better, len(test))
