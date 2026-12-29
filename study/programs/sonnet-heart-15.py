"""Compare logistic regression and naive Bayes on data.csv (target: disease)."""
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
# Category codes, not quantities
CATEGORICAL = ["chest_pain", "resting_ecg", "slope", "thal"]

data = pd.read_csv("data.csv")
X = data.drop(columns="disease")
y = data["disease"]

# Row numbers are 0-based positions, the first row after the header being 0
train_rows, test_rows = train_test_split(
    list(range(len(data))), test_size=0.25, random_state=SEED
)


def preprocess():
    # Fitted on the training rows only (inside the pipeline)
    numeric = [c for c in X.columns if c not in CATEGORICAL]
    return ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
        ],
        sparse_threshold=0,
    )


models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": GaussianNB(),
}

result = {}
for name, model in models.items():
    pipeline = make_pipeline(preprocess(), model)
    pipeline.fit(X.iloc[train_rows], y.iloc[train_rows])
    result[name] = float(pipeline.score(X.iloc[test_rows], y.iloc[test_rows]))

lr, nb = result["logistic_regression"], result["naive_bayes"]
result["better"] = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
result["test_rows"] = sorted(test_rows)

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print({k: v for k, v in result.items() if k != "test_rows"}, "n_test =", len(test_rows))
