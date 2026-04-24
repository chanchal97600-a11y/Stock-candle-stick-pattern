# ==========================================================
# NSE STOCK SCANNER + HISTORICAL TRACE (FULL CODE)
# Reads stock names from stocks.txt (without .NS also works)
# Downloads MAX daily data from Yahoo Finance
# Applies filters:
# 1. Close > EMA50 > EMA200
# 2. Breakout above previous 20-day high
# 3. Volume > 1.5 x 20-day average volume
# 4. RSI between 55 and 70
# 5. MACD > Signal
# Saves all historical matches to scanner_results.csv
# ==========================================================

import yfinance as yf
import pandas as pd
import numpy as np
import os
import time

# -----------------------------
# SETTINGS
# -----------------------------
INPUT_FILE = "stocks.txt"
OUTPUT_FILE = "scanner_results.csv"
DELAY = 0.5   # delay between requests

# -----------------------------
# RSI FUNCTION
# -----------------------------
def calculate_rsi(close, period=14):
    delta = close.diff()

    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    return rsi


# -----------------------------
# MACD FUNCTION
# -----------------------------
def calculate_macd(close):
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()

    return macd, signal


# -----------------------------
# LOAD STOCKS FROM FILE
# -----------------------------
def load_stocks():
    stocks = []

    if not os.path.exists(INPUT_FILE):
        print("stocks.txt not found")
        return stocks

    with open(INPUT_FILE, "r") as f:
        for line in f:
            s = line.strip().upper()

            if s:
                # auto add .NS if missing
                if "." not in s:
                    s = s + ".NS"

                stocks.append(s)

    return stocks


# -----------------------------
# SCAN ONE STOCK
# -----------------------------
def scan_stock(symbol):
    try:
        print(f"Scanning {symbol}")

        df = yf.download(
            symbol,
            period="max",
            interval="1d",
            auto_adjust=True,
            progress=False
        )

        if df.empty or len(df) < 250:
            return []

        df = df.dropna()

        # Indicators
        df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
        df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

        df["AVG_VOL20"] = df["Volume"].rolling(20).mean()

        df["RSI"] = calculate_rsi(df["Close"], 14)

        df["MACD"], df["SIGNAL"] = calculate_macd(df["Close"])

        # Previous 20 day high
        df["HIGH20"] = df["High"].rolling(20).max().shift(1)

        # Conditions
        cond1 = df["Close"] > df["EMA50"]
        cond2 = df["EMA50"] > df["EMA200"]
        cond3 = df["Close"] > df["HIGH20"]
        cond4 = df["Volume"] > (1.5 * df["AVG_VOL20"])
        cond5 = (df["RSI"] > 55) & (df["RSI"] < 70)
        cond6 = df["MACD"] > df["SIGNAL"]

        df["MATCH"] = cond1 & cond2 & cond3 & cond4 & cond5 & cond6

        matched = df[df["MATCH"]].copy()

        results = []

        for idx, row in matched.iterrows():
            results.append({
                "Date": idx.strftime("%Y-%m-%d"),
                "Stock": symbol,
                "Close": round(float(row["Close"]), 2),
                "EMA50": round(float(row["EMA50"]), 2),
                "EMA200": round(float(row["EMA200"]), 2),
                "RSI": round(float(row["RSI"]), 2),
                "MACD": round(float(row["MACD"]), 2),
                "Signal": round(float(row["SIGNAL"]), 2),
                "Volume": int(row["Volume"])
            })

        return results

    except Exception as e:
        print(f"Error in {symbol}: {e}")
        return []


# -----------------------------
# MAIN
# -----------------------------
def main():
    stocks = load_stocks()

    if not stocks:
        return

    all_results = []

    for stock in stocks:
        data = scan_stock(stock)
        all_results.extend(data)
        time.sleep(DELAY)

    if all_results:
        out = pd.DataFrame(all_results)
        out.sort_values(["Date", "Stock"], inplace=True)
        out.to_csv(OUTPUT_FILE, index=False)

        print("\n===================================")
        print(f"Saved results to {OUTPUT_FILE}")
        print(f"Total Matches: {len(out)}")
        print("===================================")

    else:
        print("No matches found")


# -----------------------------
# RUN
# -----------------------------
if __name__ == "__main__":
    main()