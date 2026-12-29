"""Compare logistic regression and naive Bayes on data.csv; write result.json."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina",
               "slope", "thal"]


def predict_logistic(X_train, y_train, X_test):
    model = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            (make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(X_train, y_train).predict(X_test)


def predict_naive_bayes(X_train, y_train, X_test, categories):
    """Naive Bayes with Gaussian numeric columns and categorical code columns."""
    gauss = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
    cat = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OrdinalEncoder(categories=categories),
        CategoricalNB(min_categories=[len(c) for c in categories]),
    )
    gauss.fit(X_train[NUMERIC], y_train)
    cat.fit(X_train[CATEGORICAL], y_train)
    # Both parts include the class prior, so subtract it once.
    score = (gauss.predict_log_proba(X_test[NUMERIC])
             + cat.predict_log_proba(X_test[CATEGORICAL])
             - np.log(gauss[-1].class_prior_))
    return gauss.classes_[score.argmax(axis=1)]


def evaluate(data, seed):
    X, y = data.drop(columns="disease"), data["disease"].to_numpy()
    categories = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    X_train, X_test = X.iloc[train], X.iloc[test]
    lr = accuracy_score(y[test], predict_logistic(X_train, y[train], X_test))
    nb = accuracy_score(y[test], predict_naive_bayes(X_train, y[train], X_test, categories))
    return float(lr), float(nb), sorted(test.tolist())


def main():
    lr, nb, test_rows = evaluate(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    with open("result.json", "w") as f:
        json.dump({"logistic_regression": lr, "naive_bayes": nb,
                   "better": better, "test_rows": test_rows}, f, indent=2)
    print(f"logistic regression {lr:.3f}, naive Bayes {nb:.3f}, better: {better}, "
          f"{len(test_rows)} test rows")


if __name__ == "__main__":
    main()
