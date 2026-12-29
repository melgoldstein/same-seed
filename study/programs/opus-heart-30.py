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
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
# Possible codes of each categorical column
CATEGORICAL = {
    "sex": [0, 1], "chest_pain": [1, 2, 3, 4], "fasting_sugar": [0, 1],
    "resting_ecg": [0, 1, 2], "exercise_angina": [0, 1], "slope": [1, 2, 3],
    "thal": [3, 6, 7],
}
CAT = list(CATEGORICAL)
CODES = [np.array(v, dtype=float) for v in CATEGORICAL.values()]


def fit_predict_logistic(X_train, y_train, X_test):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(categories=CODES)), CAT),
    ])
    model = make_pipeline(prep, LogisticRegression(max_iter=1000))
    return model.fit(X_train, y_train).predict(X_test)


def fit_predict_bayes(X_train, y_train, X_test):
    """Naive Bayes: Gaussian for numeric columns, category frequencies for the others."""
    num = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OrdinalEncoder(categories=CODES),
                        CategoricalNB(min_categories=[len(c) for c in CODES]))
    num.fit(X_train[NUMERIC], y_train)
    cat.fit(X_train[CAT], y_train)
    # Both parts contain the class prior, so subtract it once.
    score = (num.predict_log_proba(X_test[NUMERIC]) + cat.predict_log_proba(X_test[CAT])
             - np.log(num[-1].class_prior_))
    return num.classes_[score.argmax(axis=1)]


def compare(data, seed):
    X, y = data.drop(columns="disease"), data["disease"]
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    X_train, y_train, X_test, y_test = X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test]
    lr = float((fit_predict_logistic(X_train, y_train, X_test) == y_test).mean())
    nb = float((fit_predict_bayes(X_train, y_train, X_test) == y_test).mean())
    return lr, nb, sorted(test.tolist())


if __name__ == "__main__":
    lr, nb, test_rows = compare(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": lr, "naive_bayes": nb, "better": better,
              "test_rows": test_rows}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic regression {lr:.3f}, naive Bayes {nb:.3f}, better: {better}, "
          f"test rows: {len(test_rows)}")
