import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

df = pd.read_csv("data.csv")
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42)

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000))
logreg.fit(X_train, y_train)
acc_lr = accuracy_score(y_test, logreg.predict(X_test))

nb = GaussianNB()
nb.fit(X_train, y_train)
acc_nb = accuracy_score(y_test, nb.predict(X_test))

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
    "test_rows": sorted(int(i) for i in X_test.index),
}
with open("result.json", "w") as f:
    json.dump(result, f, indent=2)

print("rows:", len(df), "features:", X.shape[1], "test rows:", len(result["test_rows"]))
print("logistic_regression:", acc_lr, "naive_bayes:", acc_nb, "better:", better)
