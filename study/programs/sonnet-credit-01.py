"""Compare logistic regression and naive Bayes at predicting credit risk (data.csv)."""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
# Expected for columns with few distinct values: repeated quantile edges are merged.
warnings.filterwarnings("ignore", message="Bins whose width are too small")

data = pd.read_csv("data.csv")
X, y = data.drop(columns="risk"), data["risk"]
numeric = X.select_dtypes("number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]
levels = [sorted(X[c].unique()) for c in categorical]

# A random quarter of the rows is the test set; row 0 is the first row after the header.
train, test = train_test_split(np.arange(len(data)), test_size=0.25, random_state=SEED)

# Logistic regression: one-hot categories, standardised numbers.
logistic = make_pipeline(
    ColumnTransformer([
        ("cat", OneHotEncoder(categories=levels), categorical),
        ("num", StandardScaler(), numeric),
    ]),
    LogisticRegression(max_iter=5000),
)

# Naive Bayes: every feature as a category, numbers cut into (up to) 5 quantile bins.
# Bin edges come from the training rows only. Columns with few distinct values get fewer bins.
bins = [
    ("cat", OrdinalEncoder(categories=levels), categorical),
    ("num", KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile",
                             quantile_method="averaged_inverted_cdf"), numeric),
]
n_levels = [len(v) for v in levels] + [5] * len(numeric)
bayes = make_pipeline(ColumnTransformer(bins), CategoricalNB(min_categories=n_levels))

accuracy = {}
for name, model in [("logistic_regression", logistic), ("naive_bayes", bayes)]:
    model.fit(X.iloc[train], y.iloc[train])
    accuracy[name] = float(model.score(X.iloc[test], y.iloc[test]))

lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else max(accuracy, key=accuracy.get)

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in test)}
with open("result.json", "w") as f:
    json.dump(result, f)

print(accuracy, "better:", better)
