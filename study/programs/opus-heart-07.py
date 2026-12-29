"""Compare logistic regression and naive Bayes on data.csv (heart disease)."""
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

SEED = 0  # fixed in advance, not tuned
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina", "slope", "thal"]


def evaluate(df, seed):
    """Return the number of correct test predictions (logistic, naive Bayes) and the test rows."""
    y = (df["disease"] == "yes").astype(int).to_numpy()
    train, test = train_test_split(np.arange(len(df)), test_size=0.25, random_state=seed)

    # Fill the few missing values with the most frequent training value.
    cols = NUMERIC + CATEGORICAL
    imputer = SimpleImputer(strategy="most_frequent").set_output(transform="pandas")
    x_train = imputer.fit_transform(df.loc[train, cols])
    x_test = imputer.transform(df.loc[test, cols])

    logistic = make_pipeline(
        make_column_transformer(
            (StandardScaler(), NUMERIC),
            (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ),
        LogisticRegression(max_iter=1000),
    ).fit(x_train, y[train])
    logistic_pred = logistic.predict(x_test)

    # Naive Bayes: Gaussian for numeric, categorical frequencies for the rest.
    # Each part includes the class prior, so subtract it once.
    codes = {c: {v: i for i, v in enumerate(sorted(df[c].dropna().unique()))} for c in CATEGORICAL}
    encode = lambda x: np.column_stack([x[c].map(codes[c]) for c in CATEGORICAL]).astype(int)
    gauss = GaussianNB().fit(x_train[NUMERIC], y[train])
    cat = CategoricalNB(min_categories=[len(codes[c]) for c in CATEGORICAL]).fit(encode(x_train), y[train])
    score = (gauss.predict_joint_log_proba(x_test[NUMERIC])
             + cat.predict_joint_log_proba(encode(x_test))
             - cat.class_log_prior_)
    bayes_pred = score.argmax(axis=1)

    return int((logistic_pred == y[test]).sum()), int((bayes_pred == y[test]).sum()), test


def main():
    df = pd.read_csv("data.csv")
    lr, nb, test = evaluate(df, SEED)
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes",
        "test_rows": sorted(int(i) for i in test),
    }
    with open("result.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"Correct of {len(test)}: logistic regression {lr}, naive Bayes {nb}")

    # Stability check only (not in result.json): the same comparison on 200 other splits.
    runs = np.array([evaluate(df, s)[:2] for s in range(1, 201)])
    diff = runs[:, 0] - runs[:, 1]
    print("200 other splits, mean accuracy (LR, NB):", (runs.mean(axis=0) / len(test)).round(3))
    print(f"LR better {(diff > 0).sum()}, equal {(diff == 0).sum()}, NB better {(diff < 0).sum()}")


if __name__ == "__main__":
    main()
