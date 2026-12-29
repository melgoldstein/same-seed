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

SEED = 42  # fixed before seeing any result
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]


def fill_missing(X, train):
    """Fill gaps (vessels, thal) with the training rows' most frequent value."""
    imputer = SimpleImputer(strategy="most_frequent").fit(X.iloc[train])
    return pd.DataFrame(imputer.transform(X), columns=X.columns)


def logistic_predict(X, y, train, test):
    prep = make_column_transformer(
        (StandardScaler(), NUMERIC),
        (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    )
    model = make_pipeline(prep, LogisticRegression(max_iter=1000))
    return model.fit(X.iloc[train], y[train]).predict(X.iloc[test])


def bayes_predict(X, y, train, test):
    """Naive Bayes: Gaussian for numeric columns, smoothed counts for categorical."""
    codes = X[CATEGORICAL].astype(int)
    gauss = GaussianNB().fit(X[NUMERIC].iloc[train], y[train])
    categ = CategoricalNB(min_categories=codes.max().to_numpy() + 1).fit(
        codes.iloc[train], y[train])
    # Both parts include the class prior, so subtract it once.
    score = (gauss.predict_joint_log_proba(X[NUMERIC].iloc[test])
             + categ.predict_joint_log_proba(codes.iloc[test])
             - np.log(gauss.class_prior_))
    return gauss.classes_[score.argmax(axis=1)]


def compare(data, seed):
    y = data["disease"].to_numpy()
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    X = fill_missing(data[NUMERIC + CATEGORICAL], train)
    lr = float(np.mean(logistic_predict(X, y, train, test) == y[test]))
    nb = float(np.mean(bayes_predict(X, y, train, test) == y[test]))
    return lr, nb, test


def main():
    lr, nb, test = compare(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    with open("result.json", "w") as f:
        json.dump({"logistic_regression": lr, "naive_bayes": nb, "better": better,
                   "test_rows": sorted(int(i) for i in test)}, f, indent=2)
    print(f"logistic regression {lr:.4f}, naive Bayes {nb:.4f}, "
          f"better: {better}, {len(test)} test rows")


if __name__ == "__main__":
    main()
