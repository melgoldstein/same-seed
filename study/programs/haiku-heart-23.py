import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

SEED = 42

df = pd.read_csv("data.csv")
X = df.drop(columns=["disease"])
y = df["disease"].str.strip().str.lower()

# Row numbers refer to the position in the file after the header (0-based),
# so keep the original index through the split.
idx = list(range(len(df)))
train_idx, test_idx = train_test_split(idx, test_size=0.25, random_state=SEED)
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]


def make_model(clf):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)


lr = make_model(LogisticRegression(max_iter=1000))
nb = make_model(GaussianNB())
lr.fit(X_train, y_train)
nb.fit(X_train, y_train)

acc_lr = float(accuracy_score(y_test, lr.predict(X_test)))
acc_nb = float(accuracy_score(y_test, nb.predict(X_test)))

if acc_lr > acc_nb:
    better = "logistic_regression"
elif acc_nb > acc_lr:
    better = "naive_bayes"
else:
    better = "equal"

result = {
    "logistic_regression": acc_lr,
    "naive_bayes": acc_nb,
    "better": better,
    "test_rows": sorted(int(i) for i in test_idx),
}

with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print(json.dumps({k: v for k, v in result.items() if k != "test_rows"}, indent=2))
print("test rows:", len(result["test_rows"]))
