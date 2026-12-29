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

SEED = 42  # fixed in advance, for reproducibility
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina", "slope", "thal"]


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


def naive_bayes_accuracy(X_train, y_train, X_test, y_test):
    """Gaussian likelihood for numeric columns, categorical for the coded ones."""
    num = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
    cat = SimpleImputer(strategy="most_frequent").fit(X_train[CATEGORICAL])
    # Codes are small non-negative integers (at most 7), so they serve as category indices.
    gauss = GaussianNB().fit(num.transform(X_train[NUMERIC]), y_train)
    categ = CategoricalNB(min_categories=8).fit(cat.transform(X_train[CATEGORICAL]).astype(int), y_train)
    # Both parts include the class prior, so subtract it once.
    score = (gauss.predict_joint_log_proba(num.transform(X_test[NUMERIC]))
             + categ.predict_joint_log_proba(cat.transform(X_test[CATEGORICAL]).astype(int))
             - np.log(gauss.class_prior_))
    return np.mean(gauss.classes_[score.argmax(axis=1)] == y_test)


def compare(X, y, seed):
    train, test = train_test_split(np.arange(len(X)), test_size=0.25, random_state=seed)
    split = X.iloc[train], y[train], X.iloc[test], y[test]
    return float(logistic_accuracy(*split)), float(naive_bayes_accuracy(*split)), test


if __name__ == "__main__":
    data = pd.read_csv("data.csv")
    X, y = data.drop(columns="disease"), data["disease"].to_numpy(dtype=object)

    lr, nb, test = compare(X, y, SEED)
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    with open("result.json", "w") as f:
        json.dump({"logistic_regression": lr, "naive_bayes": nb, "better": better,
                   "test_rows": sorted(test.tolist())}, f, indent=2)
    print(f"test rows {len(test)}: logistic {lr:.4f}, naive Bayes {nb:.4f}, better: {better}")

    # Robustness check only (not in result.json): does the ranking hold on other splits?
    r = np.array([compare(X, y, s)[:2] for s in range(1000, 1200)])
    d = r[:, 0] - r[:, 1]
    print(f"200 other splits: mean logistic {r[:, 0].mean():.4f}, naive Bayes {r[:, 1].mean():.4f}; "
          f"logistic wins {(d > 0).sum()}, naive Bayes wins {(d < 0).sum()}, ties {(d == 0).sum()}")
