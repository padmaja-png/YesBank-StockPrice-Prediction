# ============================================================
# Project: Yes Bank Stock Price Prediction
# Objective: Predict Closing Price using ML models
# Models Used: Linear Regression & Random Forest
# ============================================================

# -----------------------------
#  Import Required Libraries
# -----------------------------

import os                          # To create folders
import pandas as pd                # For data manipulation
import numpy as np                 # For numerical operations
import matplotlib.pyplot as plt    # For plotting graphs
import seaborn as sns              # For advanced visualizations

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# -------------------------------------
#  Create Output Folders Automatically
# -------------------------------------

# This ensures that the plots folder is created before saving images
os.makedirs("outputs/plots", exist_ok=True)


# -----------------------------
#  Load the Dataset
# -----------------------------

# Load CSV file from data folder
df = pd.read_csv("data/data_YesBank_StockPrices.csv")

print("Dataset Loaded Successfully")
print(df.head())


# -----------------------------
#  Data Preprocessing
# -----------------------------

# Convert Date column into datetime format
df['Date'] = pd.to_datetime(df['Date'], format='%b-%y')


# Sort values by Date (important for time series data)
df.sort_values('Date', inplace=True)

# Reset index after sorting
df.reset_index(drop=True, inplace=True)

# Check for missing values
print("\nMissing Values:\n", df.isnull().sum())


# -----------------------------
#  Exploratory Data Analysis
# -----------------------------

# 📈 Plot Closing Price Trend
plt.figure(figsize=(10,6))
plt.plot(df['Date'], df['Close'])
plt.title("Yes Bank Closing Price Trend")
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.savefig("outputs/plots/closing_price_trend.png")
plt.close()


# 📊 Correlation Heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("outputs/plots/correlation_heatmap.png")
plt.close()


# -----------------------------
#  Feature Engineering
# -----------------------------

# Create new useful features to improve model performance

# Price Range shows daily volatility
df['Price_Range'] = df['High'] - df['Low']

# Average Price gives overall daily value
df['Avg_Price'] = (df['Open'] + df['Close']) / 2


# -----------------------------
#  Define Features and Target
# -----------------------------

# Independent Variables (Input features)
X = df[['Open', 'High', 'Low', 'Price_Range', 'Avg_Price']]

# Dependent Variable (Target)
y = df['Close']


# -----------------------------
#  Time-Based Train-Test Split
# -----------------------------

# We DO NOT shuffle stock data
# Because stock prices depend on time sequence

train_size = int(len(df) * 0.8)

X_train = X[:train_size]
X_test = X[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]


# -----------------------------
#  Linear Regression Model
# -----------------------------

lr = LinearRegression()
lr.fit(X_train, y_train)

# Predict on test data
y_pred_lr = lr.predict(X_test)

# Evaluate Linear Regression
mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)


# -----------------------------
# Random Forest Model
# -----------------------------

rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)

# Predict on test data
y_pred_rf = rf.predict(X_test)

# Evaluate Random Forest
mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)


# -----------------------------
#  Feature Importance Plot
# -----------------------------

# Random Forest provides feature importance
importances = rf.feature_importances_

plt.figure(figsize=(8,5))
plt.bar(X.columns, importances)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.savefig("outputs/plots/feature_importance.png")
plt.close()


# -----------------------------
#  Actual vs Predicted Plot
# -----------------------------

plt.figure(figsize=(10,6))
plt.plot(y_test.values, label='Actual')
plt.plot(y_pred_rf, label='Predicted')
plt.legend()
plt.title("Actual vs Predicted Closing Price")
plt.savefig("outputs/plots/actual_vs_predicted.png")
plt.close()


# -----------------------------
#  Save Model Results
# -----------------------------

with open("outputs/model_results.txt", "w") as f:

    f.write("Yes Bank Stock Price Prediction - Model Results\n\n")

    f.write("Linear Regression Results:\n")
    f.write(f"MAE: {mae_lr}\n")
    f.write(f"RMSE: {rmse_lr}\n")
    f.write(f"R2 Score: {r2_lr}\n\n")

    f.write("Random Forest Results:\n")
    f.write(f"MAE: {mae_rf}\n")
    f.write(f"RMSE: {rmse_rf}\n")
    f.write(f"R2 Score: {r2_rf}\n\n")

    # Select best model based on RMSE
    if rmse_rf < rmse_lr:
        f.write("Final Model Selected: Random Forest Regressor\n")
    else:
        f.write("Final Model Selected: Linear Regression\n")


print("\nProject executed successfully!")
print("Check outputs folder for plots and results.")
