"""Logistic regression vs naive Bayes for predicting credit risk (data.csv)."""
import json
import warnings

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 0
# Columns with only a few distinct values get fewer bins; that is expected.
warnings.filterwarnings("ignore", message="Bins whose width are too small")

data = pd.read_csv("data.csv")
X = data.drop(columns="risk")
y = data["risk"]
numeric = X.select_dtypes("number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=SEED)

# All preprocessing is fitted on the training rows only.
logistic = make_pipeline(
    ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ]),
    LogisticRegression(max_iter=5000),
)

# Naive Bayes treats every column as categorical; numbers are cut into up to 5 bins.
# The category counts come from the column names' full set of codes (no labels used),
# so a code that is absent from the training rows does not break prediction.
categories = [sorted(X[c].unique()) for c in categorical]
n_bins = 5
bayes = make_pipeline(
    ColumnTransformer([
        ("num", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                 quantile_method="averaged_inverted_cdf"), numeric),
        ("cat", OrdinalEncoder(categories=categories), categorical),
    ]),
    CategoricalNB(min_categories=[n_bins] * len(numeric) + [len(c) for c in categories]),
)

accuracy = {
    name: float(model.fit(X_train, y_train).score(X_test, y_test))
    for name, model in [("logistic_regression", logistic), ("naive_bayes", bayes)]
}
lr, nb = accuracy["logistic_regression"], accuracy["naive_bayes"]
better = "equal" if lr == nb else max(accuracy, key=accuracy.get)

result = {**accuracy, "better": better, "test_rows": sorted(int(i) for i in X_test.index)}
with open("result.json", "w") as f:
    json.dump(result, f)

print(accuracy, "better:", better, "test rows:", len(X_test))
