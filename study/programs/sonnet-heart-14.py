"""Compare logistic regression and naive Bayes at predicting heart disease."""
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

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# A random quarter of the rows is the test set.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=SEED
)

# Category codes are one-hot encoded; the other columns are standardised.
# Missing values are filled in using the training rows only.
categorical = ["chest_pain", "resting_ecg", "slope", "thal"]
numeric = [c for c in X.columns if c not in categorical]
prepare = ColumnTransformer([
    ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore",
                                                sparse_output=False)),
     categorical),
    ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                              StandardScaler()),
     numeric),
])

models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}
accuracy = {}
for name, model in models.items():
    pipeline = make_pipeline(prepare, model).fit(X_train, y_train)
    accuracy[name] = float(pipeline.score(X_test, y_test))

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"

result = {**accuracy, "better": better,
          "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print(accuracy, better, len(X_test))
