"""Compare logistic regression and naive Bayes on predicting heart disease."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 57619458  # drawn once from the operating system

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# Hold out a random quarter of the rows.
order = np.random.default_rng(SEED).permutation(len(data))
n_test = round(len(data) / 4)
test, train = np.sort(order[:n_test]), np.sort(order[n_test:])

# Missing values are filled in from the training rows only.
fill = X.iloc[train].median()
fill[["vessels", "thal"]] = X.iloc[train][["vessels", "thal"]].mode().iloc[0]
X = X.fillna(fill)
X_train, X_test = X.iloc[train], X.iloc[test]
y_train, y_test = y.iloc[train], y.iloc[test]

# Logistic regression: one-hot encode the codes that name categories.
nominal = ["chest_pain", "resting_ecg", "slope", "thal"]
prepare = ColumnTransformer(
    [("nominal", OneHotEncoder(handle_unknown="ignore"), nominal)],
    remainder=StandardScaler())
logistic = make_pipeline(prepare, LogisticRegression(max_iter=1000))
logistic.fit(X_train, y_train)

# Naive Bayes: Gaussian for the measurements, category frequencies (with
# add-one smoothing) for the category columns. One-hot columns are not given
# to GaussianNB: a category absent from one class gets a near-zero variance
# there, which distorts every prediction.
categories = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
              "exercise_angina", "slope", "thal"]
measures = [c for c in X.columns if c not in categories]
gaussian = GaussianNB().fit(X_train[measures], y_train)
frequency = CategoricalNB(min_categories=8).fit(
    X_train[categories].astype(int), y_train)
# Each part includes the class prior, so take one copy of it away.
score = (gaussian.predict_joint_log_proba(X_test[measures])
         + frequency.predict_joint_log_proba(X_test[categories].astype(int))
         - np.log(gaussian.class_prior_))

accuracy = {
    "logistic_regression": float((logistic.predict(X_test) == y_test).mean()),
    "naive_bayes": float((gaussian.classes_[score.argmax(axis=1)] == y_test).mean()),
}

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

with open("result.json", "w") as f:
    json.dump({**accuracy, "better": better, "test_rows": test.tolist()}, f)

print(f"logistic_regression {lr:.4f} ({round(lr * n_test)}/{n_test})")
print(f"naive_bayes         {nb:.4f} ({round(nb * n_test)}/{n_test})")
print("better:", better)
