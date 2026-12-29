"""Compare logistic regression and Gaussian naive Bayes on one held-out random quarter."""
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0
HERE = Path(__file__).resolve().parent


def compare(df, seed):
    X, y = df.drop(columns="grower"), df["grower"]
    train, test = train_test_split(range(len(df)), test_size=0.25, random_state=seed)
    models = {
        # The scaler is fitted on the training rows only.
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "naive_bayes": GaussianNB(),
    }
    acc = {
        name: float(m.fit(X.iloc[train], y.iloc[train]).score(X.iloc[test], y.iloc[test]))
        for name, m in models.items()
    }
    lr, nb = acc["logistic_regression"], acc["naive_bayes"]
    better = "equal" if lr == nb else max(acc, key=acc.get)
    return {**acc, "better": better, "test_rows": sorted(test)}


if __name__ == "__main__":
    result = compare(pd.read_csv(HERE / "data.csv"), SEED)
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(result)
