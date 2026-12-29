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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "vessels", "thal"]


def logistic_predict(train, y_train, test):
    model = make_pipeline(
        ColumnTransformer([
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]),
        LogisticRegression(max_iter=1000),
    )
    return model.fit(train, y_train).predict(test)


def naive_bayes_predict(train, y_train, test, n_categories):
    """Gaussian likelihood for numeric columns, categorical for coded ones."""
    g = GaussianNB().fit(train[NUMERIC], y_train)
    c = CategoricalNB(min_categories=n_categories).fit(
        train[CATEGORICAL].astype(int), y_train)
    # Both parts include the class prior, so subtract it once.
    score = (g.predict_joint_log_proba(test[NUMERIC])
             + c.predict_joint_log_proba(test[CATEGORICAL].astype(int))
             - c.class_log_prior_)
    return g.classes_[np.argmax(score, axis=1)]


def compare(data, seed):
    """Return (logistic accuracy, naive Bayes accuracy, test row numbers)."""
    X, y = data.drop(columns="disease"), data["disease"].to_numpy()
    train, test = train_test_split(np.arange(len(data)), test_size=0.25,
                                   random_state=seed)
    # Fill the few missing codes (vessels, thal) with the training set's mode.
    imputer = SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
    X_train = imputer.fit_transform(X.iloc[train])
    X_test = imputer.transform(X.iloc[test])
    n_categories = X[CATEGORICAL].max().astype(int).to_numpy() + 1
    lr = logistic_predict(X_train, y[train], X_test)
    nb = naive_bayes_predict(X_train, y[train], X_test, n_categories)
    return float(np.mean(lr == y[test])), float(np.mean(nb == y[test])), test


def main():
    lr, nb, test = compare(pd.read_csv("data.csv"), SEED)
    better = ("equal" if lr == nb else
              "logistic_regression" if lr > nb else "naive_bayes")
    with open("result.json", "w") as f:
        json.dump({"logistic_regression": lr, "naive_bayes": nb, "better": better,
                   "test_rows": sorted(test.tolist())}, f, indent=2)
    print(f"logistic regression {lr:.3f}, naive Bayes {nb:.3f}, better: {better}")


if __name__ == "__main__":
    main()
