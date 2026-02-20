
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX

import xgboost as xgb

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


# -----------------------------
# Helpers
# -----------------------------
def set_seeds(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true, y_pred, eps=1e-8):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def print_metrics(name, y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mae = float(mean_absolute_error(y_true, y_pred))
    r = rmse(y_true, y_pred)
    mp = mape(y_true, y_pred)
    print(f"\n{name} Metrics")
    print("-" * (len(name) + 8))
    print(f"MAE : {mae:.5f}")
    print(f"RMSE: {r:.5f}")
    print(f"MAPE: {mp:.2f}%")
    return {"model": name, "MAE": mae, "RMSE": r, "MAPE_%": mp}


def plot_predictions(index, y_true, preds_dict, title="Forecast vs Actual", last_n=500):
    # Plot only last_n points for readability
    if last_n is not None and last_n > 0 and len(index) > last_n:
        index = index[-last_n:]
        y_true = y_true[-last_n:]
        preds_dict = {k: v[-last_n:] for k, v in preds_dict.items()}

    plt.figure(figsize=(14, 6))
    plt.plot(index, y_true, label="Actual")
    for name, pred in preds_dict.items():
        plt.plot(index, pred, label=name)
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Global_active_power")
    plt.legend()
    plt.tight_layout()
    plt.show()


# -----------------------------
# Data prep
# -----------------------------
def load_and_prepare(filepath: str):
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"File not found: {filepath}\n"
            f"Put 'household_power_consumption.xlsx' in the same folder, or change FILE_PATH."
        )

    df = pd.read_excel(filepath, engine="openpyxl")
    print("Raw shape:", df.shape)
    print("Raw columns:", list(df.columns))

    # Combine Date + Time
    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        errors="coerce"
    )

    # Drop rows where datetime failed
    df = df.dropna(subset=["datetime"])

    # Set index + drop Date/Time
    df = df.set_index("datetime").drop(["Date", "Time"], axis=1)

    # Convert non-numeric columns if needed
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Handle missing values
    df = df.ffill().bfill()

    # Hourly resample
    df_hourly = df.resample("h").mean()

    # Basic sanity
    if "Global_active_power" not in df_hourly.columns:
        raise KeyError("Column 'Global_active_power' not found. Check your Excel column names.")

    # Feature engineering
    df_hourly["hour"] = df_hourly.index.hour
    df_hourly["dayofweek"] = df_hourly.index.dayofweek
    df_hourly["month"] = df_hourly.index.month
    df_hourly["season"] = (df_hourly["month"] % 12 // 3) + 1
    df_hourly["lag_1"] = df_hourly["Global_active_power"].shift(1)
    df_hourly["rolling_mean_3"] = df_hourly["Global_active_power"].rolling(3).mean()

    # Drop NaNs from lag/rolling
    df_hourly = df_hourly.dropna()

    print("\nHourly shape after preprocessing:", df_hourly.shape)
    print(df_hourly.head(3))
    return df_hourly


# -----------------------------
# SARIMA
# -----------------------------
def run_sarima(train, test, order=(1, 1, 1), seasonal_order=(1, 1, 1, 24)):
    model = SARIMAX(
        train["Global_active_power"],
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fit = model.fit(disp=False)
    pred = fit.forecast(steps=len(test))
    return np.asarray(pred)


# -----------------------------
# XGBoost
# -----------------------------
def run_xgboost(train, test, features, params=None, num_boost_round=200):
    if params is None:
        params = {
            "objective": "reg:squarederror",
            "eta": 0.05,
            "max_depth": 6,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "seed": 42
        }

    X_train = train[features]
    y_train = train["Global_active_power"]
    X_test = test[features]

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test)

    model = xgb.train(params, dtrain, num_boost_round=num_boost_round)
    pred = model.predict(dtest)
    return np.asarray(pred)


# -----------------------------
# LSTM Dataset & Model
# -----------------------------
class TimeSeriesDataset(Dataset):
    """
    data: numpy array (n_samples, n_features)
    seq_len: sequence length
    target_col: which column index is the target
    """
    def __init__(self, data, seq_len, target_col=0):
        self.data = data.astype(np.float32)
        self.seq_len = seq_len
        self.target_col = target_col

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + self.seq_len, self.target_col]
        return x, y


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out


def run_lstm(df_hourly, split_idx, seq_len=24, epochs=20, batch_size=64, lr=1e-3, device=None):
    # Make sure target is first col for easy inverse-transform logic
    cols = list(df_hourly.columns)
    if cols[0] != "Global_active_power":
        cols.remove("Global_active_power")
        cols = ["Global_active_power"] + cols
        df_hourly = df_hourly[cols]

    train_df = df_hourly.iloc[:split_idx].copy()
    test_df = df_hourly.iloc[split_idx:].copy()

    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df.values)
    test_scaled = scaler.transform(test_df.values)

    train_ds = TimeSeriesDataset(train_scaled, seq_len=seq_len, target_col=0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    test_ds = TimeSeriesDataset(test_scaled, seq_len=seq_len, target_col=0)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = LSTMModel(input_size=train_scaled.shape[1], hidden_size=64, num_layers=2, dropout=0.1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Training
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device).unsqueeze(1)

            optimizer.zero_grad()
            yhat = model(x)
            loss = criterion(yhat, y)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"LSTM Epoch {epoch}/{epochs} - Loss: {np.mean(losses):.6f}")

    # Prediction (scaled)
    model.eval()
    preds_scaled = []
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            yhat = model(x).cpu().numpy().reshape(-1)
            preds_scaled.append(yhat[0])

    preds_scaled = np.array(preds_scaled).reshape(-1, 1)

    # Inverse transform:
    # scaler expects full feature shape, so pad other features with zeros
    padded = np.hstack([preds_scaled, np.zeros((len(preds_scaled), train_scaled.shape[1] - 1))])
    preds = scaler.inverse_transform(padded)[:, 0]

    # Align index: because of seq_len, we lose first seq_len points in the test set
    test_index_aligned = test_df.index[seq_len:]
    y_true_aligned = test_df["Global_active_power"].values[seq_len:]

    return preds, y_true_aligned, test_index_aligned


# -----------------------------
# Main
# -----------------------------
def main():
    set_seeds(42)

    FILE_PATH = "household_power_consumption.xlsx"

    df_hourly = load_and_prepare(FILE_PATH)

    # Train/test split
    split_idx = int(0.8 * len(df_hourly))
    train = df_hourly.iloc[:split_idx]
    test = df_hourly.iloc[split_idx:]

    print("\nTrain range:", train.index.min(), "->", train.index.max(), " | rows:", len(train))
    print("Test  range:", test.index.min(), "->", test.index.max(), " | rows:", len(test))

    # ---------------- SARIMA ----------------
    print("\nFitting SARIMA...")
    sarima_pred = run_sarima(train, test, order=(1, 1, 1), seasonal_order=(1, 1, 1, 24))

    # ---------------- XGBoost ----------------
    print("\nTraining XGBoost...")
    features = [
        "hour", "dayofweek", "month", "season", "lag_1", "rolling_mean_3",
        "Global_reactive_power", "Voltage", "Global_intensity",
        "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"
    ]
    missing = [c for c in features if c not in df_hourly.columns]
    if missing:
        raise KeyError(f"Missing feature columns in your data: {missing}")

    xgb_pred = run_xgboost(train, test, features, num_boost_round=200)

    # ---------------- LSTM ----------------
    print("\nTraining LSTM...")
    lstm_pred, lstm_y_true, lstm_index = run_lstm(
        df_hourly=df_hourly,
        split_idx=split_idx,
        seq_len=24,
        epochs=20,          # increase to 50 if you want (slower)
        batch_size=64,
        lr=1e-3
    )

    # ---------------- Evaluation ----------------
    y_true = test["Global_active_power"].values
    idx = test.index

    results = []
    results.append(print_metrics("SARIMA", y_true, sarima_pred))
    results.append(print_metrics("XGBoost", y_true, xgb_pred))
    results.append(print_metrics("LSTM (aligned)", lstm_y_true, lstm_pred))

    results_df = pd.DataFrame(results)
    print("\nSummary:")
    print(results_df)

    # ---------------- Plots ----------------
    plot_predictions(
        idx, y_true,
        {"SARIMA": sarima_pred, "XGBoost": xgb_pred},
        title="SARIMA & XGBoost: Forecast vs Actual (last points)",
        last_n=500
    )

    plot_predictions(
        lstm_index, lstm_y_true,
        {"LSTM": lstm_pred},
        title="LSTM: Forecast vs Actual (aligned, last points)",
        last_n=500
    )

    # Optional: show a quick sample table
    preview = pd.DataFrame({
        "Actual": y_true[:10],
        "SARIMA": sarima_pred[:10],
        "XGBoost": xgb_pred[:10],
    }, index=idx[:10])
    print("\nPrediction preview (first 10 test rows):")
    print(preview)


if __name__ == "__main__":
    main()