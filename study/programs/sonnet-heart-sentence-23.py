"""Compare logistic regression and naive Bayes on predicting heart disease."""
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 1278727766  # drawn once from the operating system (secrets.randbits(32))

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# Missing values (vessels, thal) are filled with the training set's most frequent value.
# Logistic regression: category codes are one-hot encoded, the rest standardized.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]
logistic = make_pipeline(
    ColumnTransformer([
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), categorical),
        ("num", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              StandardScaler()), numeric),
    ]),
    LogisticRegression(max_iter=1000),
)
# Naive Bayes: Gaussian, on the columns as they are coded in the file.
bayes = make_pipeline(SimpleImputer(strategy="most_frequent"), GaussianNB())

accuracy = {}
for name, model in [("logistic_regression", logistic), ("naive_bayes", bayes)]:
    model.fit(X_train, y_train)
    accuracy[name] = float(model.score(X_test, y_test))

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "logistic_regression" if lr > nb else "naive_bayes" if nb > lr else "equal"

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"logistic regression {lr:.4f}, naive Bayes {nb:.4f}, "
      f"better: {better}, test rows: {len(X_test)}")
