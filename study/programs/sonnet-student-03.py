"""Compare logistic regression and naive Bayes at predicting `passed`."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0

data = pd.read_csv("data.csv")  # the index is the row number, first data row = 0
X = data.drop(columns="passed")
y = data["passed"]
numeric = X.select_dtypes("number").columns.tolist()
text = [c for c in X.columns if c not in numeric]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# Logistic regression: scaled numbers and one-hot text columns, fitted on training rows only.
logistic = make_pipeline(
    make_column_transformer(
        (StandardScaler(), numeric), (OneHotEncoder(handle_unknown="ignore"), text)
    ),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X_train, y_train)
logistic_accuracy = logistic.score(X_test, y_test)

# Naive Bayes: Gaussian for the numbers, categorical for the text columns.
# The category lists come from the whole file (no labels used), so that a category
# absent from the training rows cannot cause an error.
encoder = OrdinalEncoder(dtype=int).fit(X[text])
n_categories = [len(c) for c in encoder.categories_]
gaussian = GaussianNB().fit(X_train[numeric], y_train)
categorical = CategoricalNB(min_categories=n_categories).fit(
    encoder.transform(X_train[text]), y_train
)
# Both parts include the class prior, so subtract it once.
log_posterior = (
    gaussian.predict_log_proba(X_test[numeric])
    + categorical.predict_log_proba(encoder.transform(X_test[text]))
    - np.log(gaussian.class_prior_)
)
bayes_prediction = gaussian.classes_[log_posterior.argmax(axis=1)]
bayes_accuracy = float((bayes_prediction == y_test).mean())

if logistic_accuracy > bayes_accuracy:
    better = "logistic_regression"
elif bayes_accuracy > logistic_accuracy:
    better = "naive_bayes"
else:
    better = "equal"

result = {
    "logistic_regression": float(logistic_accuracy),
    "naive_bayes": bayes_accuracy,
    "better": better,
    "test_rows": sorted(int(i) for i in X_test.index),
}
with open("result.json", "w") as f:
    json.dump(result, f)

print(f"logistic regression {logistic_accuracy:.4f}, naive Bayes {bayes_accuracy:.4f}, "
      f"better: {better}, test rows: {len(X_test)}, "
      f"always 'yes' on test: {(y_test == 'yes').mean():.4f}")
