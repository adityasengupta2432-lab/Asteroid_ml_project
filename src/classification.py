import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#CREATING DATASETS

X_train = pd.read_csv("data_processed/train_processed.csv")
X_test = pd.read_csv("data_processed/test_processed.csv")
y_train = pd.read_csv("data_processed/y_train.csv").values.ravel()
y_test = pd.read_csv("data_processed/y_test.csv").values.ravel()

X_train=X_train.squeeze()
X_test=X_test.squeeze()


#ALGORITHM FIXING

rf=RandomForestClassifier()

#MODEL TRAINING

rf.fit(X_train,y_train)

#MODEL PREDICITON

y_pred=rf.predict(X_test)

#MEASUR9ING PERFORMANCE

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))


import joblib

joblib.dump(rf, "models/random_forest.pkl")

print("Model Saved Succesffuly")
