"""Compare logistic regression and naive Bayes on data.csv; writes result.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0  # fixed in advance, not chosen by looking at results
HERE = Path(__file__).resolve().parent
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina",
               "slope", "thal"]


def logistic_predict(X_train, y_train, X_test):
    model = make_pipeline(
        make_column_transformer((StandardScaler(), NUMERIC),
                                (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)),
        LogisticRegression(max_iter=1000))
    return model.fit(X_train, y_train).predict(X_test)


def naive_bayes_predict(X_train, y_train, X_test):
    """Gaussian likelihood for numeric columns, categorical for coded columns."""
    gauss = GaussianNB().fit(X_train[NUMERIC], y_train)
    # The codes are small non-negative integers; 8 covers all of them (max 7).
    cat = CategoricalNB(min_categories=8).fit(X_train[CATEGORICAL].astype(int), y_train)
    # Each term includes the class prior, so subtract it once.
    score = (gauss.predict_joint_log_proba(X_test[NUMERIC])
             + cat.predict_joint_log_proba(X_test[CATEGORICAL].astype(int))
             - np.log(gauss.class_prior_))
    return gauss.classes_[score.argmax(axis=1)]


def evaluate(data, seed):
    """Return correct counts (logistic regression, naive Bayes) and the test rows."""
    X, y = data[NUMERIC + CATEGORICAL], data["disease"].to_numpy()
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    # Six missing values (vessels, thal): fill with the most frequent training value.
    imputer = SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
    X_train, X_test = imputer.fit_transform(X.iloc[train]), imputer.transform(X.iloc[test])
    lr = int((logistic_predict(X_train, y[train], X_test) == y[test]).sum())
    nb = int((naive_bayes_predict(X_train, y[train], X_test) == y[test]).sum())
    return lr, nb, test


def main():
    lr, nb, test = evaluate(pd.read_csv(HERE / "data.csv"), SEED)
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes",
        "test_rows": sorted(int(i) for i in test),
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(f"Test rows: {len(test)}; logistic regression {lr} correct, naive Bayes {nb} correct")


if __name__ == "__main__":
    main()
