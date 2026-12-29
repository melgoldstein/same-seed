"""Compare logistic regression and naive Bayes at predicting `passed` in data.csv."""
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
X = data.drop(columns="passed")
y = data["passed"]
numeric = X.select_dtypes("number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]

train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)

# Logistic regression: standardised numbers, one-hot categories.
logistic = make_pipeline(
    ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X.iloc[train], y.iloc[train])
logistic_accuracy = float((logistic.predict(X.iloc[test]) == y.iloc[test]).mean())

# Naive Bayes: Gaussian for the numeric columns, categorical for the others.
# The category codes come from the column values only, never from `passed`.
codes = np.column_stack([pd.factorize(X[c], sort=True)[0] for c in categorical])
gaussian = GaussianNB().fit(X[numeric].iloc[train], y.iloc[train])
discrete = CategoricalNB(min_categories=codes.max(axis=0) + 1).fit(codes[train], y.iloc[train])
# Independence lets the two parts be added; the class prior is in both, so remove one.
log_posterior = (
    gaussian.predict_log_proba(X[numeric].iloc[test])
    + discrete.predict_log_proba(codes[test])
    - np.log(gaussian.class_prior_)
)
bayes_prediction = gaussian.classes_[log_posterior.argmax(axis=1)]
bayes_accuracy = float((bayes_prediction == y.iloc[test]).mean())

if np.isclose(logistic_accuracy, bayes_accuracy):
    better = "equal"
else:
    better = "logistic_regression" if logistic_accuracy > bayes_accuracy else "naive_bayes"

result = {
    "logistic_regression": logistic_accuracy,
    "naive_bayes": bayes_accuracy,
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f)

print(f"logistic regression {logistic_accuracy:.4f}, naive Bayes {bayes_accuracy:.4f}, better: {better}")
print(f"always answering 'yes' would score {(y.iloc[test] == 'yes').mean():.4f}")
