# 🚀 Asteroid Risk Analysis & Prediction using Machine Learning

## Overview

This project explores asteroid data and applies machine learning techniques to solve two key problems:

* Classification: Predict whether an asteroid is potentially hazardous
* Regression: Predict continuous asteroid properties such as semi-major axis or diameter

The goal is to understand asteroid behavior and build predictive models using real-world astronomical data.

---

## Dataset Description

The dataset contains both physical and orbital parameters of asteroids.

Some important features include:

* H: Absolute magnitude (brightness)
* diameter: Size of the asteroid (in km)
* albedo: Reflectivity of the asteroid surface
* a: Semi-major axis
* q: Perihelion distance
* i: Orbital inclination
* om: Longitude of ascending node
* w: Argument of perihelion
* ma: Mean anomaly
* n: Mean motion
* per: Orbital period
* moid: Minimum orbit intersection distance (used for hazard detection)

---

## Exploratory Data Analysis (EDA)

During EDA, a few important patterns were observed:

* The diameter distribution is highly right-skewed
* Most asteroids are small, with only a few large ones
* Some features show relationships that can influence predictions

---

## Data Preprocessing

The following steps were applied before training the models:

* Handled missing values
* Split the dataset into training and testing sets
* Applied feature scaling where required (StandardScaler)

---

## Models Used

### Classification Models

* Logistic Regression
* Decision Tree
* Random Forest
* K-Nearest Neighbors

#### Results (Accuracy)

KNN → 0.997720
Logistic Regression → 0.997731
Decision Tree → 0.999901
Random Forest → 0.999937

Random Forest performed the best, though all models achieved very high accuracy.

---

### Regression Models

* Linear Regression
* Random Forest Regressor
* XGBoost Regressor

#### Results (R² Score)

Linear Regression → 0.40
Random Forest → 0.18
XGBoost → 0.24

Linear Regression performed the best among the tested models.

---

## Observations

* Classification performed extremely well due to clear patterns in the data
* Regression performance was limited due to skewed data and outliers
* Model choice and data distribution both play a major role in performance

---

## Future Improvements

* Apply log transformation on diameter to handle skewness
* Try additional models such as SVR or Gradient Boosting
* Perform hyperparameter tuning
* Improve feature engineering

---

## Tech Stack

Python, NumPy, Pandas, Scikit-learn, XGBoost, Matplotlib, Seaborn

---

## Project Structure

ASTEROID_2/

* data_processed/
* model_1/
* model_2/
* models/
* reports/
* src/
* dataset.csv

---

## Conclusion

This project demonstrates how machine learning can be applied to asteroid data for both classification and regression tasks. While classification results were very strong, regression highlighted challenges such as skewed data and complex relationships.

---

## Author

Aditya Sengupta
