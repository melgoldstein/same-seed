"""Compare logistic regression and naive Bayes on data.csv (target: disease)."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0

# Codes in these columns are categories; the rest are quantities.
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate",
           "st_depression", "vessels"]

data = pd.read_csv("data.csv")
X = data[NUMERIC + CATEGORICAL]
y = data["disease"]

train, test = train_test_split(np.arange(len(data)), test_size=0.25,
                               random_state=SEED)
X_train, X_test = X.iloc[train], X.iloc[test]
y_train, y_test = y.iloc[train], y.iloc[test]

# Logistic regression: scaled quantities and one-hot categories.
# Missing values are filled using the training rows only.
logistic = make_pipeline(
    ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X_train, y_train)
acc_logistic = float((logistic.predict(X_test) == y_test).mean())

# Naive Bayes: Gaussian for quantities, categorical for categories.
numeric_imputer = SimpleImputer(strategy="median")
gaussian = GaussianNB().fit(numeric_imputer.fit_transform(X_train[NUMERIC]), y_train)

categorical_prep = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
)
codes_train = categorical_prep.fit_transform(X_train[CATEGORICAL]).astype(int)
codes_test = categorical_prep.transform(X_test[CATEGORICAL]).astype(int)
n_categories = [data[c].nunique() for c in CATEGORICAL]
assert codes_test.min() >= 0, "test set has a category not seen in training"
categorical = CategoricalNB(min_categories=n_categories).fit(codes_train, y_train)

# Combine the two parts; the class prior is in both, so remove it once.
log_posterior = (
    gaussian.predict_log_proba(numeric_imputer.transform(X_test[NUMERIC]))
    + categorical.predict_log_proba(codes_test)
    - np.log(gaussian.class_prior_)
)
predicted = gaussian.classes_[log_posterior.argmax(axis=1)]
acc_bayes = float((predicted == y_test).mean())

if np.isclose(acc_logistic, acc_bayes):
    better = "equal"
else:
    better = "logistic_regression" if acc_logistic > acc_bayes else "naive_bayes"

result = {
    "logistic_regression": acc_logistic,
    "naive_bayes": acc_bayes,
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}), len(test))
