import joblib
import pandas as pd

# Load model
model = joblib.load("models/linear_regression.pkl")

# Load some test data
X_test = pd.read_csv("data_processed/test_processed.csv")

# Take sample (just 1 row)
sample = X_test.iloc[:1]

# Predict
prediction = model.predict(sample)

print("Prediction:", prediction)