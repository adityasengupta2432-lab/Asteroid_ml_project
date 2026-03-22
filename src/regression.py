import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# =========================
# LOAD DATA (from root)
# =========================
X_train = pd.read_csv("data_processed/train_processed.csv")
X_test = pd.read_csv("data_processed/test_processed.csv")
y_train = pd.read_csv("data_processed/y_train.csv")
y_test = pd.read_csv("data_processed/y_test.csv")

# =========================
# TRAIN MODEL
# =========================
model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# PREDICTIONS
# =========================
y_pred = model.predict(X_test)

# =========================
# EVALUATION
# =========================
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# =========================
# OUTPUT
# =========================
print("MSE:", mse)
print("R2 Score:", r2)

print("MSE:", mse)
print("R2 Score:", r2)

import joblib
joblib.dump(model, "models/linear_regression.pkl")

print("Model saved successfully!")