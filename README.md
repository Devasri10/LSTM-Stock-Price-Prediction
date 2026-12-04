# LSTM-Stock-Price-Prediction
A time-series forecasting project that uses a Long Short-Term Memory (LSTM) neural network to learn patterns in NVIDIA (NVDA) historical closing prices and estimate subsequent closing prices.
The project is implemented in a Jupyter Notebook using Python, yfinance, Pandas, NumPy, Matplotlib, Plotly, scikit-learn, and TensorFlow/Keras.

## Project Overview
1. Downloads historical NVIDIA stock data using yfinance.
2. Explores and visualizes the stock data.
3. Calculates moving averages and exponential moving averages.
4. Uses the daily closing price as the prediction target.
5. Scales the data with MinMaxScaler.
6. Creates input sequences containing the previous 50 trading observations.
7. Trains a multi-layer LSTM model.
8. Generates predictions for the test period.
9. Evaluates predictions using MAE and RMSE.
10. Saves the trained model as stock_model.h5.

# Dataset
- Company: NVIDIA Corporation
- Ticker: NVDA
- Data source: Yahoo Finance, accessed through the yfinance Python library
- Configured date range: January 1, 2020 to August 15, 2026 (the end date is exclusive in yfinance)
- Target variable: Closing price (Close)
- Input features used by the model: Historical closing prices

# Model Architecture
The project uses a Sequential Keras model with three LSTM layers and dropout regularization.
Training configuration
- Optimizer: Adam
- Loss function: Mean Squared Error (MSE)
- Metric monitored during training: Mean Absolute Error (MAE)
- Epochs: 50
- Batch size: 32
- Input sequence length: 50 observations
- Train/test split: 70% / 30%, preserving chronological order
The MinMaxScaler is fitted on the training closing prices and then applied to the test-period inputs. Predictions are inverse-transformed to the original price scale before calculating the reported error metrics.

## Repository Structure

```text
LSTM-Stock-Price-Prediction/
│
├── README.md
├── nvda.csv
├── stock_model.h5
└── stock_price_prediction.ipynb
```
# Evaluation
- The notebook evaluates the predictions against the actual test-period closing prices using MAE and RMSE metrics.
- The obtained values in this project are MAE - 12.7153 and RMSE - 15.0580.

# Limitations
- The model uses only historical closing prices; it does not include technical indicators, news, company fundamentals, or broader market information as model inputs.
- A 50-observation input window is used to predict the next observation in the prepared sequence.
- Stock markets are affected by many unpredictable factors. Historical patterns do not guarantee future performance.
- The test split is chronological, but it does not include cross-validation or hyperparameter tuning.

# Future Improvements
- Compare LSTM results with baseline models and other time-series approaches.
- Experiment with sequence length, layer sizes, dropout, and training settings.
- Add additional input features and evaluate whether they improve performance.
- Include a clearly separated validation set and more robust time-series evaluation.
- Save plots and evaluation results to make experiments easier to compare.
