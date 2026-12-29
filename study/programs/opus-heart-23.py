"""Compare logistic regression and naive Bayes on data.csv; write result.json."""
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
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]


def logistic_accuracy(X_train, y_train, X_test, y_test):
    model = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            (make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(X_train, y_train).score(X_test, y_test)


def naive_bayes_accuracy(X_train, y_train, X_test, y_test, levels):
    """Gaussian likelihood for numeric columns, categorical likelihood for the rest."""
    num = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
    cat = SimpleImputer(strategy="most_frequent").fit(X_train[CATEGORICAL])

    def codes(X):
        filled = cat.transform(X[CATEGORICAL])
        return np.column_stack([np.searchsorted(l, filled[:, i]) for i, l in enumerate(levels)])

    gauss = GaussianNB().fit(num.transform(X_train[NUMERIC]), y_train)
    categ = CategoricalNB(min_categories=[len(l) for l in levels]).fit(codes(X_train), y_train)
    # Each model's posterior contains the class prior, so subtract it once.
    score = (gauss.predict_log_proba(num.transform(X_test[NUMERIC]))
             + categ.predict_log_proba(codes(X_test)) - np.log(gauss.class_prior_))
    return np.mean(gauss.classes_[score.argmax(axis=1)] == y_test)


def compare(data, seed):
    X, y = data.drop(columns="disease"), data["disease"].to_numpy()
    levels = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    split = X.iloc[train], y[train], X.iloc[test], y[test]
    return logistic_accuracy(*split), naive_bayes_accuracy(*split, levels), test


if __name__ == "__main__":
    lr, nb, test = compare(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    result = {"logistic_regression": float(lr), "naive_bayes": float(nb), "better": better,
              "test_rows": sorted(int(i) for i in test)}
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(result)
