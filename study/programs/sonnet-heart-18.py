"""Compare logistic regression and naive Bayes on predicting heart disease."""
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
HERE = Path(__file__).resolve().parent
# Codes with more than two levels, treated as categories rather than quantities
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv(HERE / "data.csv")
X, y = data.drop(columns="disease"), data["disease"]
numeric = [c for c in X.columns if c not in CATEGORICAL]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

models = {"logistic_regression": LogisticRegression(max_iter=1000), "naive_bayes": GaussianNB()}
accuracy = {}
for name, model in models.items():
    # Same preprocessing for both, fitted on the training rows only
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL),
    ])
    pipeline = make_pipeline(prepare, model).fit(X_train, y_train)
    accuracy[name] = float(pipeline.score(X_test, y_test))

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in X_test.index)}
(HERE / "result.json").write_text(json.dumps(result, indent=2))
print(json.dumps({**accuracy, "better": better, "n_test": len(X_test)}))
