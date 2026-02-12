# Yes Bank Stock Price Prediction

## 📌 Project Overview
This project predicts the closing stock price of Yes Bank using historical stock data.  
It is a supervised machine learning regression problem.

---

## 📊 Dataset Description
The dataset contains the following features:

- Date
- Open
- High
- Low
- Close

The Date column was converted into datetime format for proper time-series handling.

---

## ⚙️ Feature Engineering
Two additional features were created:

- Price Range = High - Low
- Average Price = (Open + Close) / 2

These features help improve model performance.

---

## 🤖 Machine Learning Models Used

- Linear Regression
- Random Forest Regressor

---

## 📈 Evaluation Metrics

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score

Random Forest performed better and was selected as the final model.

---

## 📂 Outputs Generated

- Closing Price Trend Plot
- Correlation Heatmap
- Feature Importance Plot
- Actual vs Predicted Comparison Plot
- Model Results Text File

---

## 🚀 How to Run the Project

1. Install dependencies:
   pip install -r requirements.txt

2. Run the script:
   python main.py

---

## 👩‍💻 Developed By
Padmaja Purohit
