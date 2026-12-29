"""Logistic regression vs naive Bayes for credit risk (data.csv -> result.json)."""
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
X_train, X_test = X.iloc[train], X.iloc[test]
y_train, y_test = y.iloc[train], y.iloc[test]

# Logistic regression: one-hot categories, standardised numbers.
logistic = make_pipeline(
    ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X_train, y_train)
logistic_pred = logistic.predict(X_test)

# Naive Bayes: categorical likelihoods for the text columns, Gaussian for the
# numeric ones, combined under the independence assumption.
# The category list comes from the column definitions of the whole file (no labels used).
encoder = OrdinalEncoder().fit(X[categorical])
cat_nb = CategoricalNB(min_categories=[len(c) for c in encoder.categories_])
cat_nb.fit(encoder.transform(X_train[categorical]), y_train)
num_nb = GaussianNB().fit(X_train[numeric], y_train)

# Each model's log posterior includes the class prior, so subtract it once.
log_post = (
    cat_nb.predict_log_proba(encoder.transform(X_test[categorical]))
    + num_nb.predict_log_proba(X_test[numeric])
    - np.log(num_nb.class_prior_)
)
bayes_pred = num_nb.classes_[log_post.argmax(axis=1)]

acc_lr = float(np.mean(logistic_pred == y_test))
acc_nb = float(np.mean(bayes_pred == y_test))
if np.isclose(acc_lr, acc_nb):
    better = "equal"
else:
    better = "logistic_regression" if acc_lr > acc_nb else "naive_bayes"

result = {
    "logistic_regression": acc_lr,
    "naive_bayes": acc_nb,
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f)
print(f"logistic_regression={acc_lr:.3f} naive_bayes={acc_nb:.3f} better={better}")
