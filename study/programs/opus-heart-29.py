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
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina",
               "slope", "thal"]


def logistic_predict(X_train, y_train, X_test):
    model = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            (make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(X_train, y_train).predict(X_test)


def naive_bayes_predict(X_train, y_train, X_test, levels):
    """Gaussian likelihood for numeric columns, categorical for the rest."""
    num = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
    cat = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OrdinalEncoder(categories=levels),
    ).fit(X_train[CATEGORICAL])
    gauss = GaussianNB().fit(num.transform(X_train[NUMERIC]), y_train)
    categ = CategoricalNB(min_categories=[len(c) for c in levels]).fit(
        cat.transform(X_train[CATEGORICAL]), y_train)
    # Each part includes the class prior, so subtract it once.
    score = (gauss.predict_joint_log_proba(num.transform(X_test[NUMERIC]))
             + categ.predict_joint_log_proba(cat.transform(X_test[CATEGORICAL]))
             - np.log(gauss.class_prior_))
    return gauss.classes_[score.argmax(axis=1)]


def evaluate(data, seed):
    X, y = data.drop(columns="disease"), data["disease"]
    levels = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    args = X.iloc[train], y.iloc[train], X.iloc[test]
    truth = y.iloc[test].to_numpy()
    lr = float((logistic_predict(*args) == truth).mean())
    nb = float((naive_bayes_predict(*args, levels) == truth).mean())
    return lr, nb, test


if __name__ == "__main__":
    lr, nb, test = evaluate(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": lr, "naive_bayes": nb, "better": better,
              "test_rows": sorted(int(i) for i in test)}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"logistic regression {lr:.3f}, naive Bayes {nb:.3f}, better: {better}, n={len(test)}")
