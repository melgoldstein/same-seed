"""Does logistic regression or naive Bayes predict `passed` better?"""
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

data = pd.read_csv("data.csv")
X = data.drop(columns="passed")
y = data["passed"]
numeric = X.select_dtypes("number").columns.tolist()
text = [c for c in X.columns if c not in numeric]

train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)

# Logistic regression: scaled numbers and one-hot encoded text columns.
logistic = make_pipeline(
    make_column_transformer((StandardScaler(), numeric), (OneHotEncoder(handle_unknown="ignore"), text)),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X.iloc[train], y.iloc[train])
logistic_accuracy = float((logistic.predict(X.iloc[test]) == y.iloc[test]).mean())

# Naive Bayes: Gaussian for the number columns, categorical for the text columns.
gaussian = GaussianNB().fit(X.iloc[train][numeric], y.iloc[train])
# The category lists come from the whole file (no labels used), so no test value is unknown.
encoder = OrdinalEncoder(categories=[sorted(X[c].unique()) for c in text])
codes = encoder.fit_transform(X[text]).astype(int)
categorical = CategoricalNB(min_categories=[X[c].nunique() for c in text]).fit(codes[train], y.iloc[train])
# Both parts include the class prior, so subtract it once.
scores = (
    gaussian.predict_joint_log_proba(X.iloc[test][numeric])
    + categorical.predict_joint_log_proba(codes[test])
    - np.log(gaussian.class_prior_)
)
bayes_accuracy = float((gaussian.classes_[scores.argmax(axis=1)] == y.iloc[test]).mean())

if logistic_accuracy > bayes_accuracy:
    better = "logistic_regression"
elif bayes_accuracy > logistic_accuracy:
    better = "naive_bayes"
else:
    better = "equal"

result = {
    "logistic_regression": logistic_accuracy,
    "naive_bayes": bayes_accuracy,
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f)

print(f"logistic regression {logistic_accuracy:.4f}, naive Bayes {bayes_accuracy:.4f}, test rows {len(test)}")
