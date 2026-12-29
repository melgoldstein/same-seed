"""Compare logistic regression and naive Bayes on data.csv; writes result.json."""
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
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina",
               "slope", "thal"]


def fit_predict_lr(X_train, y_train, X_test):
    model = make_pipeline(
        ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(X_train, y_train).predict(X_test)


def fit_predict_nb(X_train, y_train, X_test):
    """Naive Bayes with Gaussian numeric and categorical (Laplace-smoothed) features."""
    # The codes are small non-negative integers, as CategoricalNB needs.
    gauss = GaussianNB().fit(X_train[NUMERIC], y_train)
    cat = CategoricalNB(min_categories=8).fit(X_train[CATEGORICAL].astype(int), y_train)
    # Each part includes the class prior, so subtract it once.
    score = (gauss.predict_joint_log_proba(X_test[NUMERIC])
             + cat.predict_joint_log_proba(X_test[CATEGORICAL].astype(int))
             - np.log(gauss.class_prior_))
    return gauss.classes_[score.argmax(axis=1)]


def evaluate(df, seed):
    """Return (LR correct, NB correct, test row numbers) for one random split."""
    X, y = df[NUMERIC + CATEGORICAL], df["disease"]
    train, test = train_test_split(np.arange(len(df)), test_size=0.25, random_state=seed)
    # A few values of vessels and thal are missing: use the training set's most common value.
    imputer = SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
    X_train = imputer.fit_transform(X.iloc[train])
    X_test = imputer.transform(X.iloc[test])
    y_train, y_test = y.iloc[train], y.iloc[test].to_numpy()
    lr = int((fit_predict_lr(X_train, y_train, X_test) == y_test).sum())
    nb = int((fit_predict_nb(X_train, y_train, X_test) == y_test).sum())
    return lr, nb, sorted(int(i) for i in test)


def main():
    lr, nb, test_rows = evaluate(pd.read_csv("data.csv"), SEED)
    n = len(test_rows)
    result = {
        "logistic_regression": lr / n,
        "naive_bayes": nb / n,
        "better": "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes",
        "test_rows": test_rows,
    }
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic regression {lr}/{n}, naive Bayes {nb}/{n}, better: {result['better']}")


if __name__ == "__main__":
    main()
