"""Compare logistic regression and naive Bayes at predicting credit risk (data.csv -> result.json)."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42

data = pd.read_csv("data.csv")
X, y = data.drop(columns="risk"), data["risk"]
numeric = X.select_dtypes("number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]

# A random quarter of the rows is the test set.
train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)
X_train, X_test, y_train, y_test = X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]

# Logistic regression: one-hot categories, standardised numbers (fitted on training rows only).
logistic = make_pipeline(
    ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),
    ]),
    LogisticRegression(max_iter=5000),
)
logistic.fit(X_train, y_train)
logistic_accuracy = float(logistic.score(X_test, y_test))

# Naive Bayes: categorical likelihoods for text columns, Gaussian likelihoods for numbers.
# Category names are listed from the whole file so that none is unknown at test time.
encoder = OrdinalEncoder(categories=[sorted(X[c].unique()) for c in categorical])
C_train = encoder.fit_transform(X_train[categorical]).astype(int)
C_test = encoder.transform(X_test[categorical]).astype(int)
nb_cat = CategoricalNB(min_categories=[len(c) for c in encoder.categories])
nb_cat.fit(C_train, y_train)
nb_num = GaussianNB().fit(X_train[numeric], y_train)
# Each part includes the class prior, so subtract it once.
joint = (nb_cat.predict_joint_log_proba(C_test)
         + nb_num.predict_joint_log_proba(X_test[numeric])
         - nb_cat.class_log_prior_)
nb_prediction = nb_cat.classes_[joint.argmax(axis=1)]
bayes_accuracy = float((nb_prediction == y_test).mean())

if np.isclose(logistic_accuracy, bayes_accuracy):
    better = "equal"
else:
    better = "logistic_regression" if logistic_accuracy > bayes_accuracy else "naive_bayes"

with open("result.json", "w") as f:
    json.dump({
        "logistic_regression": logistic_accuracy,
        "naive_bayes": bayes_accuracy,
        "better": better,
        "test_rows": sorted(int(i) for i in test),
    }, f, indent=2)

print(f"logistic regression {logistic_accuracy:.3f}, naive Bayes {bayes_accuracy:.3f}, better: {better}")
