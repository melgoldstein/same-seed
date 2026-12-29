"""Compare logistic regression and naive Bayes on data.csv; write result.json."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0

data = pd.read_csv("data.csv")
X, y = data.drop(columns="risk"), data["risk"]
numeric = list(X.select_dtypes("number").columns)
categorical = [c for c in X.columns if c not in numeric]

train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)
X_train, X_test = X.iloc[train], X.iloc[test]
y_train, y_test = y.iloc[train], y.iloc[test]

# Logistic regression: one-hot categories, standardised numbers.
logistic = make_pipeline(
    ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", StandardScaler(), numeric),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X_train, y_train)
logistic_accuracy = float((logistic.predict(X_test) == y_test).mean())

# Naive Bayes: categorical likelihoods for the text columns, Gaussian for the numbers.
codes = X[categorical].apply(lambda c: c.astype("category").cat.codes)
categorical_nb = CategoricalNB(min_categories=codes.nunique().to_numpy())
categorical_nb.fit(codes.iloc[train], y_train)
gaussian_nb = GaussianNB().fit(X_train[numeric], y_train)
# Each part includes the class prior, so subtract it once.
scores = (categorical_nb.predict_joint_log_proba(codes.iloc[test])
          + gaussian_nb.predict_joint_log_proba(X_test[numeric])
          - categorical_nb.class_log_prior_)
bayes_prediction = categorical_nb.classes_[scores.argmax(axis=1)]
bayes_accuracy = float((bayes_prediction == y_test).mean())

if np.isclose(logistic_accuracy, bayes_accuracy):
    better = "equal"
elif logistic_accuracy > bayes_accuracy:
    better = "logistic_regression"
else:
    better = "naive_bayes"

result = {
    "logistic_regression": logistic_accuracy,
    "naive_bayes": bayes_accuracy,
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f)
print({k: v for k, v in result.items() if k != "test_rows"})
print("always-good baseline:", float((y_test == "good").mean()))
