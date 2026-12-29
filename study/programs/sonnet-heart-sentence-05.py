"""Compare logistic regression and naive Bayes for predicting heart disease."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 1137376946  # drawn once from the operating system (Python's secrets module)

data = pd.read_csv("data.csv")  # index = row number, first row after header is 0
X = data.drop(columns="disease")
y = data["disease"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# Number-coded columns that are categories. Missing values (in vessels and thal)
# are filled using the training rows only.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]

models = {
    "logistic_regression": make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), categorical),
        ]),
        LogisticRegression(max_iter=1000),
    ),
    # Gaussian naive Bayes on the columns as they are coded in the file.
    "naive_bayes": make_pipeline(SimpleImputer(strategy="median"), GaussianNB()),
}

accuracy = {
    name: float(model.fit(X_train, y_train).score(X_test, y_test))
    for name, model in models.items()
}

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(accuracy, better, len(X_test))
