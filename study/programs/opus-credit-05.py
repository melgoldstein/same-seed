"""Compare logistic regression and naive Bayes on data.csv; write result.json."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 0

data = pd.read_csv(HERE / "data.csv")
y = data["risk"].to_numpy()
X = data.drop(columns="risk")
num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
# Integer codes for CategoricalNB (labels only; nothing is learned from the test set)
codes = X[cat].apply(lambda s: s.astype("category").cat.codes).to_numpy()
n_codes = codes.max(axis=0) + 1


def predict_lr(train, test):
    model = make_pipeline(
        make_column_transformer(
            (StandardScaler(), num), (OneHotEncoder(handle_unknown="ignore"), cat)
        ),
        LogisticRegression(max_iter=5000),
    )
    return model.fit(X.iloc[train], y[train]).predict(X.iloc[test])


def predict_nb(train, test):
    """Naive Bayes for mixed data: Gaussian numeric and categorical columns."""
    g = GaussianNB().fit(X[num].iloc[train], y[train])
    c = CategoricalNB(min_categories=n_codes).fit(codes[train], y[train])
    # Each part includes the class prior, so subtract it once.
    score = (
        g.predict_joint_log_proba(X[num].iloc[test])
        + c.predict_joint_log_proba(codes[test])
        - np.log(g.class_prior_)
    )
    return g.classes_[score.argmax(axis=1)]


def evaluate(seed):
    train, test = train_test_split(np.arange(len(X)), test_size=0.25, random_state=seed)
    return test, predict_lr(train, test) == y[test], predict_nb(train, test) == y[test]


test, lr_ok, nb_ok = evaluate(SEED)
lr, nb = float(lr_ok.mean()), float(nb_ok.mean())
better = "equal" if lr == nb else "logistic_regression" if lr > nb else "naive_bayes"
result = {
    "logistic_regression": lr,
    "naive_bayes": nb,
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
(HERE / "result.json").write_text(json.dumps(result, indent=2))
print(f"LR {lr:.3f}  NB {nb:.3f}  better: {better}")
print(f"always 'good': {(y[test] == 'good').mean():.3f}")
print(f"only LR right: {(lr_ok & ~nb_ok).sum()}, only NB right: {(nb_ok & ~lr_ok).sum()}")

# Robustness check (not in result.json): the same comparison on 100 other splits
runs = np.array([[a.mean(), b.mean()] for _, a, b in map(evaluate, range(1, 101))])
d = runs[:, 0] - runs[:, 1]
print(f"100 other splits: LR {runs[:, 0].mean():.3f}  NB {runs[:, 1].mean():.3f}; "
      f"LR better {(d > 0).sum()}, NB better {(d < 0).sum()}, equal {(d == 0).sum()}; "
      f"sd of difference {d.std(ddof=1):.3f}")
