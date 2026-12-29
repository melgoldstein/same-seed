"""Compare logistic regression and naive Bayes on data.csv; writes result.json."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
CATEGORICAL = ["sex", "chest_pain", "fasting_sugar", "resting_ecg",
               "exercise_angina", "slope", "thal"]

data = pd.read_csv("data.csv")  # index = row number, first data row is 0
X = data.drop(columns="disease")
y = data["disease"]
numeric = [c for c in X.columns if c not in CATEGORICAL]

# Random quarter of the rows as the test set.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED)


def preprocess():
    # Missing values (vessels, thal) are filled using the training rows only.
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore",
                                            sparse_output=False)), CATEGORICAL),
    ])


models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}
accuracy = {
    name: float(make_pipeline(preprocess(), model)
                .fit(X_train, y_train).score(X_test, y_test))
    for name, model in models.items()
}

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else (
    "logistic_regression" if lr > nb else "naive_bayes")

result = {**accuracy, "better": better,
          "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(accuracy, "better:", better, "test rows:", len(X_test))
