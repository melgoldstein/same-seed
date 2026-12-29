"""Compare logistic regression and Gaussian naive Bayes on data.csv."""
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
SEED = 0

data = pd.read_csv(HERE / "data.csv")
X = data.drop(columns="grower").to_numpy(float)
y = data["grower"].to_numpy()


def correct_counts(seed):
    """Return the test rows and each model's number of correct predictions."""
    train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    # The scaler is fitted on the training rows only.
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "naive_bayes": GaussianNB(),
    }
    return test, {
        name: int((m.fit(X[train], y[train]).predict(X[test]) == y[test]).sum())
        for name, m in models.items()
    }


if __name__ == "__main__":
    test, correct = correct_counts(SEED)
    lr, nb = correct["logistic_regression"], correct["naive_bayes"]
    result = {
        "logistic_regression": lr / len(test),
        "naive_bayes": nb / len(test),
        "better": "equal" if lr == nb else max(correct, key=correct.get),
        "test_rows": sorted(int(i) for i in test),
    }
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(correct, "correct of", len(test), "->", result["better"])
