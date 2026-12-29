"""Compare logistic regression and naive Bayes on one random 75/25 split of data.csv."""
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

SEED = 42
NUMERIC = ["age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression", "vessels"]
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg", "exercise_angina", "slope", "thal"]

data = pd.read_csv("data.csv")
X, y = data[NUMERIC + CATEGORICAL], data["disease"]
train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)

# Logistic regression: scaled numbers, one-hot categories.
# Missing values are filled using the training rows only.
logistic = make_pipeline(
    ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ]),
    LogisticRegression(max_iter=1000),
)
logistic.fit(X.iloc[train], y.iloc[train])


# Naive Bayes: Gaussian for the numbers, categorical for the categories.
# The two log posteriors are added and the class prior, counted twice, is removed once.
numeric_nb = make_pipeline(SimpleImputer(strategy="median"), GaussianNB())
numeric_nb.fit(X.iloc[train][NUMERIC], y.iloc[train])

imputer = SimpleImputer(strategy="most_frequent")
encoder = OrdinalEncoder()
# Category lists come from all rows (no labels used), so a level seen only in the test set is allowed.
encoder.fit(X[CATEGORICAL].dropna())
codes = encoder.transform(pd.DataFrame(imputer.fit(X.iloc[train][CATEGORICAL]).transform(X[CATEGORICAL]),
                                       columns=CATEGORICAL)).astype(int)
categorical_nb = CategoricalNB(min_categories=[len(c) for c in encoder.categories_])
categorical_nb.fit(codes[train], y.iloc[train])

joint = (numeric_nb.predict_log_proba(X.iloc[test][NUMERIC])
         + categorical_nb.predict_log_proba(codes[test])
         - categorical_nb.class_log_prior_)
bayes_prediction = categorical_nb.classes_[joint.argmax(axis=1)]

lr_accuracy = float((logistic.predict(X.iloc[test]) == y.iloc[test]).mean())
nb_accuracy = float((bayes_prediction == y.iloc[test]).mean())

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
    json.dump(result, f, indent=2)
print(json.dumps(result))
