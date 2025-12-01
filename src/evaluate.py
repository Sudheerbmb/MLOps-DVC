import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, f1_score
import json

df = pd.read_csv("data/raw/iris.csv")
X = df.drop("species", axis=1)
y = df["species"]

model = pickle.load(open("models/model.pkl", "rb"))
pred = model.predict(X)

metrics = {
    "accuracy": float(accuracy_score(y, pred)),
    "f1_score": float(f1_score(y, pred, average="weighted"))
}

with open("metrics/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Evaluation metrics saved")
