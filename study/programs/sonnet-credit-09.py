"""Compare logistic regression and naive Bayes on predicting credit risk (data.csv)."""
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
X = data.drop(columns="risk")
y = data["risk"]
numeric = X.select_dtypes("number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]

train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)

# Logistic regression: one-hot categories, standardised numbers.
logistic = make_pipeline(
    ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X.iloc[train], y.iloc[train])
lr_accuracy = float((logistic.predict(X.iloc[test]) == y.iloc[test]).mean())

# Naive Bayes: Gaussian for the numeric columns, categorical for the others.
# The encoder sees all rows only to list the category codes (no labels involved).
encoder = OrdinalEncoder().fit(X[categorical])
codes = encoder.transform(X[categorical]).astype(int)
gaussian = GaussianNB().fit(X[numeric].iloc[train], y.iloc[train])
discrete = CategoricalNB(min_categories=[len(c) for c in encoder.categories_])
discrete.fit(codes[train], y.iloc[train])
# Add the two log joint probabilities and remove the class prior counted twice.
joint = (
    gaussian.predict_joint_log_proba(X[numeric].iloc[test])
    + discrete.predict_joint_log_proba(codes[test])
    - np.log(gaussian.class_prior_)
)
nb_accuracy = float((gaussian.classes_[joint.argmax(axis=1)] == y.iloc[test]).mean())

if np.isclose(lr_accuracy, nb_accuracy):
    better = "equal"
else:
    better = "logistic_regression" if lr_accuracy > nb_accuracy else "naive_bayes"

result = {
    "logistic_regression": lr_accuracy,
    "naive_bayes": nb_accuracy,
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f)
print({k: v for k, v in result.items() if k != "test_rows"}, len(test))
