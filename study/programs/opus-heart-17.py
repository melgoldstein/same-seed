"""Compare logistic regression and naive Bayes on data.csv; writes result.json."""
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
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "vessels", "thal"]


def fit_predict_logistic(X_train, y_train, X_test):
    model = make_pipeline(
        make_column_transformer(
            (StandardScaler(), NUMERIC),
            (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ),
        LogisticRegression(max_iter=5000),
    )
    return model.fit(X_train, y_train).predict(X_test)


def fit_predict_bayes(X_train, y_train, X_test):
    """Naive Bayes: normal densities for numeric columns, level frequencies
    (add-one smoothing) for categorical columns."""
    gauss = GaussianNB().fit(X_train[NUMERIC], y_train)
    # Codes of the category levels (all values in the data are small integers).
    cat_train = X_train[CATEGORICAL].astype(int)
    cat_test = X_test[CATEGORICAL].astype(int)
    n_levels = np.maximum(cat_train.max(), cat_test.max()).to_numpy() + 1
    cat = CategoricalNB(min_categories=n_levels).fit(cat_train, y_train)
    # Both parts include the class prior, so take it off once.
    score = (gauss.predict_joint_log_proba(X_test[NUMERIC])
             + cat.predict_joint_log_proba(cat_test)
             - np.log(gauss.class_prior_))
    return gauss.classes_[score.argmax(axis=1)]


def compare(data, seed):
    X, y = data[NUMERIC + CATEGORICAL], data["disease"]
    train, test = train_test_split(np.arange(len(data)), test_size=0.25,
                                   random_state=seed)
    # Fill the few missing values with the most common training value.
    imputer = SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
    X_train = imputer.fit_transform(X.iloc[train])
    X_test = imputer.transform(X.iloc[test])
    y_train, y_test = y.iloc[train], y.iloc[test].to_numpy()
    lr = float((fit_predict_logistic(X_train, y_train, X_test) == y_test).mean())
    nb = float((fit_predict_bayes(X_train, y_train, X_test) == y_test).mean())
    return lr, nb, sorted(int(i) for i in test)


if __name__ == "__main__":
    lr, nb, test_rows = compare(pd.read_csv("data.csv"), SEED)
    better = ("equal" if lr == nb
              else "logistic_regression" if lr > nb else "naive_bayes")
    with open("result.json", "w") as f:
        json.dump({"logistic_regression": lr, "naive_bayes": nb,
                   "better": better, "test_rows": test_rows}, f, indent=2)
    print(f"logistic regression {lr:.3f}, naive Bayes {nb:.3f}, better: {better}")
