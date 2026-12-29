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

SEED = 42
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina",
               "slope", "thal"]


def logistic_regression(train, y, test):
    model = make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            (make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(train, y).predict(test)


def naive_bayes(train, y, test, levels):
    """Gaussian likelihood for numeric columns, categorical likelihood for coded ones."""
    num = SimpleImputer(strategy="median").fit(train[NUMERIC])
    # The code lists only fix the possible values; all frequencies come from train.
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"),
                        OrdinalEncoder(categories=levels)).fit(train[CATEGORICAL])
    g = GaussianNB().fit(num.transform(train[NUMERIC]), y)
    c = CategoricalNB(min_categories=[len(v) for v in levels]).fit(
        cat.transform(train[CATEGORICAL]), y)
    # Each joint log-likelihood includes the class prior, so subtract it once.
    score = (g.predict_joint_log_proba(num.transform(test[NUMERIC]))
             + c.predict_joint_log_proba(cat.transform(test[CATEGORICAL]))
             - np.log(g.class_prior_))
    return g.classes_[score.argmax(axis=1)]


def evaluate(data, seed):
    X, y = data.drop(columns="disease"), data["disease"]
    levels = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    Xtr, ytr, Xte, yte = X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test]
    lr = float((logistic_regression(Xtr, ytr, Xte) == yte).mean())
    nb = float((naive_bayes(Xtr, ytr, Xte, levels) == yte).mean())
    return lr, nb, sorted(int(i) for i in test)


def main():
    lr, nb, rows = evaluate(pd.read_csv("data.csv"), SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    with open("result.json", "w") as f:
        json.dump({"logistic_regression": lr, "naive_bayes": nb, "better": better,
                   "test_rows": rows}, f, indent=2)
    print(f"logistic regression {lr:.4f}, naive Bayes {nb:.4f}, better: {better}, "
          f"{len(rows)} test rows")


if __name__ == "__main__":
    main()
