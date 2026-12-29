"""Compare logistic regression and naive Bayes on one random 25% test set."""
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
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 0
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]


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


def naive_bayes_predict(X_train, y_train, X_test):
    """Gaussian likelihoods for numeric columns, categorical ones for the codes."""
    num = SimpleImputer(strategy="median").fit(X_train[NUMERIC])
    cat = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        # Unseen codes become 0; every known code is shifted up by one.
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
    ).fit(X_train[CATEGORICAL])
    A, B = num.transform(X_train[NUMERIC]), cat.transform(X_train[CATEGORICAL]) + 1
    gauss = GaussianNB().fit(A, y_train)
    categ = CategoricalNB(min_categories=(B.max(axis=0) + 1).astype(int)).fit(B, y_train)
    # Both joint log-likelihoods contain the class prior, so subtract it once.
    score = (gauss.predict_joint_log_proba(num.transform(X_test[NUMERIC]))
             + categ.predict_joint_log_proba(cat.transform(X_test[CATEGORICAL]) + 1)
             - np.log(gauss.class_prior_))
    return gauss.classes_[score.argmax(axis=1)]


def evaluate(data, seed):
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    X, y = data[NUMERIC + CATEGORICAL], data["disease"].to_numpy()
    args = X.iloc[train], y[train], X.iloc[test]
    # Compare counts of correct predictions, so that ties are exact.
    lr = int((logistic_predict(*args) == y[test]).sum())
    nb = int((naive_bayes_predict(*args) == y[test]).sum())
    better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
    return {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }


if __name__ == "__main__":
    result = evaluate(pd.read_csv(HERE / "data.csv"), SEED)
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if k != "test_rows"}, len(result["test_rows"]))
