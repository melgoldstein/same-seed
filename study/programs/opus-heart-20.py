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

SEED = 0
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate",
           "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]


def logistic_accuracy(X_train, y_train, X_test, y_test):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    model = make_pipeline(prep, LogisticRegression(max_iter=1000))
    return model.fit(X_train, y_train).score(X_test, y_test)


def naive_bayes_accuracy(X_train, y_train, X_test, y_test):
    """Gaussian likelihood for numeric columns, categorical for the coded ones."""
    num = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
    cat = SimpleImputer(strategy="most_frequent").fit(X_train[CATEGORICAL])
    gaussian = GaussianNB().fit(num.transform(X_train[NUMERIC]), y_train)
    # Number the codes seen in training 1, 2, ... for CategoricalNB.
    codes = [np.unique(c) for c in cat.transform(X_train[CATEGORICAL]).T]

    def encode(X):
        # Index 0 is reserved for a code not seen in training.
        values = cat.transform(X[CATEGORICAL])
        return np.column_stack([
            np.where(np.isin(v, c), np.searchsorted(c, v) + 1, 0)
            for v, c in zip(values.T, codes)])

    categorical = CategoricalNB().fit(encode(X_train), y_train)
    # Both parts include the class prior, so subtract it once.
    score = (gaussian.predict_joint_log_proba(num.transform(X_test[NUMERIC]))
             + categorical.predict_joint_log_proba(encode(X_test))
             - np.log(gaussian.class_prior_))
    return float(np.mean(gaussian.classes_[score.argmax(axis=1)] == y_test))


def compare(data, seed):
    X, y = data[NUMERIC + CATEGORICAL], data["disease"].to_numpy()
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    split = X.iloc[train], y[train], X.iloc[test], y[test]
    return float(logistic_accuracy(*split)), naive_bayes_accuracy(*split), test


def main():
    lr, nb, test = compare(pd.read_csv("data.csv"), SEED)
    better = ("equal" if np.isclose(lr, nb)
              else "logistic_regression" if lr > nb else "naive_bayes")
    result = {"logistic_regression": lr, "naive_bayes": nb, "better": better,
              "test_rows": sorted(test.tolist())}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(lr, nb, better, len(test))


if __name__ == "__main__":
    main()
