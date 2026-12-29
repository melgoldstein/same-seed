"""Compare logistic regression and naive Bayes on one random 25% hold-out set."""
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
categorical = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
numeric = [c for c in X.columns if c not in categorical]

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
logistic_accuracy = float(np.mean(logistic.predict(X_test) == y_test))

# Naive Bayes: categorical likelihoods for the categories, Gaussian for the numbers.
encoder = OrdinalEncoder().fit(X[categorical])  # category names only, no labels
n_categories = [len(c) for c in encoder.categories_]
cat_nb = CategoricalNB(min_categories=n_categories)
cat_nb.fit(encoder.transform(X_train[categorical]), y_train)
num_nb = GaussianNB().fit(X_train[numeric], y_train)
# Each part includes the class prior, so subtract it once.
scores = (
    cat_nb.predict_log_proba(encoder.transform(X_test[categorical]))
    + num_nb.predict_log_proba(X_test[numeric])
    - cat_nb.class_log_prior_
)
bayes_accuracy = float(np.mean(cat_nb.classes_[scores.argmax(axis=1)] == y_test))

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
