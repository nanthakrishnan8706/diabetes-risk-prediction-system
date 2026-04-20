import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

df = pd.read_csv("data/diabetes.csv")

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

pickle.dump(model, open("model/model.pkl", "wb"))

print("Model trained")