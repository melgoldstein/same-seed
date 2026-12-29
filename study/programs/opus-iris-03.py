"""Compare logistic regression and Gaussian naive Bayes on a random 25% test set."""
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0  # fixed so the split is reproducible
HERE = Path(__file__).resolve().parent


def evaluate(X, y, seed):
    train, test = train_test_split(range(len(X)), test_size=0.25, random_state=seed)
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "naive_bayes": GaussianNB(),
    }
    acc = {}
    for name, model in models.items():
        model.fit(X.iloc[train], y.iloc[train])
        acc[name] = float(accuracy_score(y.iloc[test], model.predict(X.iloc[test])))
    return acc, sorted(test)


def main():
    df = pd.read_csv(HERE / "data.csv")
    acc, test = evaluate(df.drop(columns="species"), df["species"], SEED)
    lr, nb = acc["logistic_regression"], acc["naive_bayes"]
    better = "equal" if lr == nb else max(acc, key=acc.get)
    result = {**acc, "better": better, "test_rows": test}
    (HERE / "result.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
