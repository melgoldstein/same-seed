"""Compare logistic regression and naive Bayes on data.csv (target: risk)."""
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
numeric = list(X.select_dtypes("number").columns)
categorical = [c for c in X.columns if c not in numeric]

train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)
X_train, X_test = X.iloc[train], X.iloc[test]
y_train, y_test = y.iloc[train], y.iloc[test]

# Logistic regression: one-hot text columns, standardised numbers.
logistic = make_pipeline(
    ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),
    ]),
    LogisticRegression(max_iter=5000),
)
logistic.fit(X_train, y_train)
logistic_pred = logistic.predict(X_test)

# Naive Bayes: categorical likelihoods for text columns, Gaussian for numbers.
# The category list comes from the column values only, never from the labels.
encoder = OrdinalEncoder(categories=[sorted(X[c].unique()) for c in categorical], dtype=int)
codes = encoder.fit_transform(X[categorical])
nb_cat = CategoricalNB(min_categories=[len(c) for c in encoder.categories_])
nb_cat.fit(codes[train], y_train)
nb_num = GaussianNB().fit(X_train[numeric], y_train)
# Both parts include the class prior, so subtract it once.
log_posterior = (
    nb_cat.predict_log_proba(codes[test])
    + nb_num.predict_log_proba(X_test[numeric])
    - np.log(nb_num.class_prior_)
)
bayes_pred = nb_num.classes_[log_posterior.argmax(axis=1)]

# Compare counts of correct answers, so equality is exact.
lr_correct = int((logistic_pred == y_test).sum())
nb_correct = int((bayes_pred == y_test).sum())
better = ("logistic_regression" if lr_correct > nb_correct
          else "naive_bayes" if nb_correct > lr_correct else "equal")

result = {
    "logistic_regression": lr_correct / len(test),
    "naive_bayes": nb_correct / len(test),
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f)

print({k: v for k, v in result.items() if k != "test_rows"}, "test size:", len(test))
print("always 'good' accuracy:", (y_test == "good").mean())
