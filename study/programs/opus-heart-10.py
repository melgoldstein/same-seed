"""Logistic regression vs naive Bayes for heart disease, on one random 25% test set."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42  # fixed before any result was seen
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "vessels", "thal"]

data = pd.read_csv("data.csv")
X = data[NUMERIC + CATEGORICAL]
y = (data["disease"] == "yes").astype(int).to_numpy()
# The possible codes of each categorical column (no use of the labels).
CODES = [np.sort(X[c].dropna().unique()) for c in CATEGORICAL]


def preprocess(encoder):
    """Fill missing values from the training rows, scale numbers, encode categories."""
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), encoder), CATEGORICAL),
    ], sparse_threshold=0)


def logistic_accuracy(train, test):
    model = make_pipeline(preprocess(OneHotEncoder(categories=CODES)),
                          LogisticRegression(max_iter=5000))
    model.fit(X.iloc[train], y[train])
    return float(np.mean(model.predict(X.iloc[test]) == y[test]))


def naive_bayes_accuracy(train, test):
    """Gaussian likelihoods for numeric columns, categorical ones for the rest."""
    prep = preprocess(OrdinalEncoder(categories=CODES))
    a, b = prep.fit_transform(X.iloc[train]), prep.transform(X.iloc[test])
    k = len(NUMERIC)
    gauss = GaussianNB().fit(a[:, :k], y[train])
    cat = CategoricalNB(min_categories=[len(c) for c in CODES]).fit(a[:, k:], y[train])
    # Both parts include the class prior, so take it out once.
    score = (gauss.predict_joint_log_proba(b[:, :k])
             + cat.predict_joint_log_proba(b[:, k:]) - np.log(gauss.class_prior_))
    return float(np.mean(score.argmax(axis=1) == y[test]))


def compare(seed):
    train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=seed)
    return logistic_accuracy(train, test), naive_bayes_accuracy(train, test), test


lr, nb, test = compare(SEED)
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
with open("result.json", "w") as f:
    json.dump({"logistic_regression": lr, "naive_bayes": nb, "better": better,
               "test_rows": sorted(int(i) for i in test)}, f, indent=2)
print(f"test rows {len(test)}  logistic {lr:.4f}  naive Bayes {nb:.4f}  better: {better}")

# How much does the answer depend on the split? (printed only, not in result.json)
r = np.array([compare(s)[:2] for s in range(1000, 1200)])
d = r[:, 0] - r[:, 1]
print(f"200 other splits: mean logistic {r[:, 0].mean():.4f}, naive Bayes {r[:, 1].mean():.4f}; "
      f"logistic better {np.sum(d > 0)}, naive Bayes better {np.sum(d < 0)}, "
      f"equal {np.sum(d == 0)}; sd of difference {d.std():.4f}")
