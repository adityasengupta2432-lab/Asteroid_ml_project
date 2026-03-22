import pandas as pd
import joblib

rf=joblib.load("models/random_forest.pkl")

X_test=pd.read_csv("data_processed/test_processed.csv")

value=X_test.iloc[:1]

result=rf.predict(value)

print("Predicition:", result)