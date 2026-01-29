# ===============================
# House Price Prediction Project
# ===============================

# 1. Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib


# 2. Load the dataset
# Ensure 'train.csv' is in the same folder
data = pd.read_csv("train.csv")

print("Dataset Loaded Successfully!\n")
print(data.head())


# 3. Select features and target
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
X = data[features]
y = data['SalePrice']


# 4. Check missing values
print("\nMissing Values:")
print(X.isnull().sum())


# 5. Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# 6. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


# 7. Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")


# 8. Make Predictions on Test Data
y_pred = model.predict(X_test)


# 9. Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Metrics:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)


# 10. Feature Importance
coeff_df = pd.DataFrame(
    model.coef_,
    features,
    columns=['Coefficient']
)

print("\nFeature Importance:")
print(coeff_df)


# 11. Custom House Price Prediction
# Example: 1500 sq ft, 3 bedrooms, 2 bathrooms
sample_house = pd.DataFrame(
    [[1500, 3, 2]],
    columns=['GrLivArea', 'BedroomAbvGr', 'FullBath']
)

sample_scaled = scaler.transform(sample_house)
predicted_price = model.predict(sample_scaled)

print("\nPredicted House Price for sample input:")
print("₹", round(predicted_price[0], 2))


# 12. Visualization: Actual vs Predicted Prices
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()


# 13. Residual Plot
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals)
plt.axhline(y=0)
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()


# 14. Save the trained model and scaler
joblib.dump(model, "house_price_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and Scaler saved successfully!")
