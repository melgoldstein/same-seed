"""Compare logistic regression and naive Bayes at predicting `passed`."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 0  # split used for result.json
REPEATS = 200  # extra random splits, printed only, to show how stable the result is

data = pd.read_csv(HERE / "data.csv")
y = (data["passed"] == "yes").to_numpy().astype(int)
X = data.drop(columns="passed")
num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
# Integer codes for CategoricalNB; the coding uses no information about y.
codes = X[cat].apply(lambda s: s.astype("category").cat.codes).to_numpy()
n_levels = codes.max(axis=0) + 1


def evaluate(seed):
    """Return test rows, true labels and both models' predictions."""
    train, test = train_test_split(np.arange(len(X)), test_size=0.25, random_state=seed)

    lr = make_pipeline(
        make_column_transformer(
            (StandardScaler(), num), (OneHotEncoder(handle_unknown="ignore"), cat)
        ),
        LogisticRegression(max_iter=5000),
    ).fit(X.iloc[train], y[train])

    # Naive Bayes: Gaussian for numeric columns, categorical for text columns.
    # Each log joint contains the class prior, so subtract it once.
    gnb = GaussianNB().fit(X[num].iloc[train], y[train])
    cnb = CategoricalNB(min_categories=n_levels).fit(codes[train], y[train])
    joint = (
        gnb.predict_joint_log_proba(X[num].iloc[test])
        + cnb.predict_joint_log_proba(codes[test])
        - np.log(gnb.class_prior_)
    )
    return test, y[test], lr.predict(X.iloc[test]), joint.argmax(axis=1)


test, truth, p_lr, p_nb = evaluate(SEED)
a_lr, a_nb = accuracy_score(truth, p_lr), accuracy_score(truth, p_nb)
better = "equal" if a_lr == a_nb else "logistic_regression" if a_lr > a_nb else "naive_bayes"
result = {
    "logistic_regression": float(a_lr),
    "naive_bayes": float(a_nb),
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
(HERE / "result.json").write_text(json.dumps(result, indent=2))

print(f"n_test={len(test)} LR={a_lr:.4f} NB={a_nb:.4f} better={better}")
print(f"always 'yes': {truth.mean():.4f}")
lr_ok, nb_ok = p_lr == truth, p_nb == truth
print(f"only LR right: {(lr_ok & ~nb_ok).sum()}, only NB right: {(nb_ok & ~lr_ok).sum()}")

acc = []
for s in range(1, REPEATS + 1):
    _, t, a, b = evaluate(s)
    acc.append((np.mean(a == t), np.mean(b == t)))
acc = np.array(acc)
d = acc[:, 0] - acc[:, 1]
print(f"{REPEATS} other splits: mean LR={acc[:, 0].mean():.4f} NB={acc[:, 1].mean():.4f}; "
      f"LR better {(d > 0).sum()}, equal {(d == 0).sum()}, NB better {(d < 0).sum()}")
