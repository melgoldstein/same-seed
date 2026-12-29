"""Compare logistic regression and naive Bayes at predicting the grower of a wine."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 0  # split used for result.json
N_REPEATS = 200  # extra splits, printed only, to show how much the split matters

data = pd.read_csv(HERE / "data.csv")
X = data.drop(columns="grower").to_numpy(float)
y = data["grower"].to_numpy()


def evaluate(seed):
    """Return the test rows and each model's number of correct test predictions."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    models = {
        # The scaler is fitted on the training rows only, inside the pipeline.
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000)
        ),
        "naive_bayes": GaussianNB(),
    }
    correct = {
        name: int((m.fit(X[train], y[train]).predict(X[test]) == y[test]).sum())
        for name, m in models.items()
    }
    return test, correct


test, correct = evaluate(SEED)
lr, nb = correct["logistic_regression"], correct["naive_bayes"]
better = "equal" if lr == nb else max(correct, key=correct.get)
result = {
    "logistic_regression": lr / len(test),
    "naive_bayes": nb / len(test),
    "better": better,
    "test_rows": sorted(int(i) for i in test),
}
(HERE / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(f"Test set of {len(test)}: logistic regression {lr}, naive Bayes {nb} correct -> {better}")

runs = [evaluate(seed)[1] for seed in range(1, N_REPEATS + 1)]
a = np.array([r["logistic_regression"] for r in runs])
b = np.array([r["naive_bayes"] for r in runs])
print(
    f"{N_REPEATS} other splits: mean accuracy {a.mean() / len(test):.4f} vs {b.mean() / len(test):.4f}; "
    f"LR better {(a > b).sum()}, NB better {(b > a).sum()}, equal {(a == b).sum()}"
)
