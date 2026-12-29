"""Compare logistic regression and naive Bayes on data.csv; write result.json."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 0
data = pd.read_csv("data.csv")
y = data["risk"].to_numpy()
X = data.drop(columns="risk")
num = list(X.select_dtypes("number").columns)
cat = [c for c in X.columns if c not in num]
# Integer codes for CategoricalNB; these use no information about the outcome.
codes = X[cat].apply(lambda s: s.astype("category").cat.codes).to_numpy()
n_codes = codes.max(axis=0) + 1


def correct_counts(train, test):
    """Number of correct test predictions of (logistic regression, naive Bayes)."""
    lr = make_pipeline(
        make_column_transformer(
            (StandardScaler(), num), (OneHotEncoder(handle_unknown="ignore"), cat)
        ),
        LogisticRegression(max_iter=5000),
    ).fit(X.iloc[train], y[train])

    # Naive Bayes for mixed columns: Gaussian for numbers, categorical for codes.
    # Each part's joint log-likelihood includes the class prior, so remove one.
    g = GaussianNB().fit(X[num].iloc[train], y[train])
    c = CategoricalNB(min_categories=n_codes).fit(codes[train], y[train])
    score = (
        g.predict_joint_log_proba(X[num].iloc[test])
        + c.predict_joint_log_proba(codes[test])
        - np.log(g.class_prior_)
    )
    nb_pred = g.classes_[score.argmax(axis=1)]
    return int((lr.predict(X.iloc[test]) == y[test]).sum()), int((nb_pred == y[test]).sum())


def split(seed):
    return train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)


train, test = split(SEED)
lr, nb = correct_counts(train, test)
result = {
    "logistic_regression": lr / len(test),
    "naive_bayes": nb / len(test),
    "better": "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes",
    "test_rows": sorted(int(i) for i in test),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)
print({k: v for k, v in result.items() if k != "test_rows"})
print("Always 'good':", (y[test] == "good").mean())

# Check only (not in result.json): does the ranking depend on the random split?
r = np.array([correct_counts(*split(s)) for s in range(1, 101)]) / len(test)
d = r[:, 0] - r[:, 1]
print("100 other splits, mean accuracy LR, NB:", r.mean(axis=0),
      "| LR better:", (d > 0).sum(), "equal:", (d == 0).sum(), "NB better:", (d < 0).sum())
