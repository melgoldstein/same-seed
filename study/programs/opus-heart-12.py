"""Logistic regression vs naive Bayes on data.csv; writes result.json."""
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

SEED = 42
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression"]
# Coded categories (vessels is a 0-3 count, treated as categories too).
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "vessels", "thal"]

df = pd.read_csv("data.csv")
X = df[NUMERIC + CATEGORICAL]
y = (df["disease"] == "yes").astype(int)
# Category codes only (the possible values), so rare codes are always known.
LEVELS = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]


def logistic_accuracy(train, test):
    # Missing values (6 in vessels/thal) are filled with the training mode.
    model = make_pipeline(
        make_column_transformer(
            (StandardScaler(), NUMERIC),
            (make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(categories=LEVELS)), CATEGORICAL)),
        LogisticRegression(max_iter=1000))
    model.fit(X.iloc[train], y.iloc[train])
    return np.sum(model.predict(X.iloc[test]) == y.iloc[test]) / len(test)


def bayes_accuracy(train, test):
    # Gaussian likelihood for numeric columns, frequencies for categorical ones.
    # Both parts include the class prior, so it is subtracted once.
    imputer = SimpleImputer(strategy="most_frequent").fit(X[CATEGORICAL].iloc[train])

    def codes(rows):
        filled = imputer.transform(X[CATEGORICAL].iloc[rows])
        return np.column_stack([np.searchsorted(lv, filled[:, j])
                                for j, lv in enumerate(LEVELS)])

    g = GaussianNB().fit(X[NUMERIC].iloc[train], y.iloc[train])
    c = CategoricalNB(min_categories=[len(lv) for lv in LEVELS])
    c.fit(codes(train), y.iloc[train])
    score = (g.predict_joint_log_proba(X[NUMERIC].iloc[test])
             + c.predict_joint_log_proba(codes(test)) - c.class_log_prior_)
    return np.sum(score.argmax(axis=1) == y.iloc[test]) / len(test)


def compare(seed):
    train, test = train_test_split(np.arange(len(df)), test_size=0.25, random_state=seed)
    return logistic_accuracy(train, test), bayes_accuracy(train, test), test


lr, nb, test = compare(SEED)
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
with open("result.json", "w") as f:
    json.dump({"logistic_regression": float(lr), "naive_bayes": float(nb),
               "better": better, "test_rows": sorted(int(i) for i in test)}, f, indent=2)
print(f"Test set ({len(test)} rows): logistic {lr:.3f}, naive Bayes {nb:.3f} -> {better}")

# Stability check only (not in result.json): how much does the split matter?
runs = np.array([compare(s)[:2] for s in range(1000, 1200)])
d = runs[:, 0] - runs[:, 1]
print(f"200 other splits: mean logistic {runs[:, 0].mean():.3f}, naive Bayes "
      f"{runs[:, 1].mean():.3f}; logistic better {np.sum(d > 0)}, "
      f"naive Bayes better {np.sum(d < 0)}, equal {np.sum(d == 0)}")
