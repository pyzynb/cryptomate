# ==========================================
# CryptoMate PRO — Web App (Streamlit)
# Full English Version | Clean UI | No Smoothing
# ==========================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="CryptoMate PRO", layout="wide")

# ----------------------------
# Header
# ----------------------------
st.title("💎 CryptoMate PRO")
st.markdown("### Educational Crypto Analysis Platform Built with Python")
st.info("Disclaimer: This project is for educational purposes only. It is NOT financial advice and does NOT guarantee profit.")

# ----------------------------
# Sidebar Controls
# ----------------------------
st.sidebar.header("Settings")

crypto_options = {
"Bitcoin": "BTC-USD",
"Ethereum": "ETH-USD",
"Solana": "SOL-USD",
"BNB": "BNB-USD",
"XRP": "XRP-USD",
"Cardano": "ADA-USD",
"Dogecoin": "DOGE-USD",
"Litecoin": "LTC-USD",
"Chainlink": "LINK-USD",
"Polygon": "MATIC-USD",
}

selected_name = st.sidebar.selectbox("Select Cryptocurrency", list(crypto_options.keys()))
symbol = crypto_options[selected_name]

period_map = {
"6 Months": "6mo",
"1 Year": "1y",
"2 Years": "2y",
"5 Years": "5y"
}

period_label = st.sidebar.selectbox("Select Period", list(period_map.keys()), index=1)
period = period_map[period_label]

investment = st.sidebar.number_input("Investment Amount (USD)", min_value=0.0, value=1000.0, step=100.0)

# ----------------------------
# Load Data
# ----------------------------
@st.cache_data
def load_data(sym, per):
    return yf.download(sym, period=per, interval="1d")

with st.spinner("Fetching market data..."):
    data = load_data(symbol, period)

if data is None or data.empty or "Close" not in data.columns:
    st.error("No data available. Try another asset or time period.")
    st.stop()

# ----------------------------
# Indicators
# ----------------------------
data["MA20"] = data["Close"].rolling(20).mean()
data["MA50"] = data["Close"].rolling(50).mean()

delta = data["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()

rs = avg_gain / avg_loss.replace(0, np.nan)
data["RSI"] = 100 - (100 / (1 + rs))

data["Returns"] = data["Close"].pct_change()

daily_volatility = data["Returns"].std()
annual_volatility = daily_volatility * np.sqrt(365)

latest_price = float(data["Close"].iloc[-1])
latest_rsi = float(data["RSI"].dropna().iloc[-1]) if data["RSI"].dropna().shape[0] else np.nan
ma20 = float(data["MA20"].dropna().iloc[-1]) if data["MA20"].dropna().shape[0] else np.nan
ma50 = float(data["MA50"].dropna().iloc[-1]) if data["MA50"].dropna().shape[0] else np.nan

# ----------------------------
# Recommendation Logic
# ----------------------------
def generate_recommendation(rsi_val, ma20_val, ma50_val):
    if np.isnan(rsi_val) or np.isnan(ma20_val) or np.isnan(ma50_val):
        return ("WAIT", "Not enough data for a clear signal.")
    elif rsi_val < 30 and ma20_val > ma50_val:
        return("BUY","RSI indicates oversold + short-term trend is upward.")
    elif rsi_val > 70 and ma20_val < ma50_val:
        return ("SELL", "RSI indicates overbought + short-term trend is downward.")
    else:
        return ("WAIT", "No strong confirmation signal at the moment.")

recommendation, reason = generate_recommendation(latest_rsi, ma20, ma50)

# ----------------------------
# Metrics Display
# ----------------------------
col1, col2, col3, col4 = st.columns(4)

col1.metric("Current Price", f"${latest_price:,.2f}")
col2.metric("RSI", "N/A" if np.isnan(latest_rsi) else f"{latest_rsi:.2f}")
col3.metric("Trend", "N/A" if (np.isnan(ma20) or np.isnan(ma50)) else ("Uptrend" if ma20 > ma50 else "Downtrend"))
col4.metric("Annual Volatility", f"{annual_volatility:.4f}")

st.markdown("---")

# ----------------------------
# Investment Simulation
# ----------------------------
data["Cumulative_Return"] = (1 + data["Returns"].fillna(0)).cumprod()
data["Portfolio_Value"] = investment * data["Cumulative_Return"]

final_value = float(data["Portfolio_Value"].iloc[-1])
profit_loss = final_value - investment

# Strategy Backtest
data["Signal"] = 0
data.loc[(data["RSI"] < 30) & (data["MA20"] > data["MA50"]), "Signal"] = 1
data.loc[(data["RSI"] > 70) & (data["MA20"] < data["MA50"]), "Signal"] = -1

data["Strategy_Return"] = data["Signal"].shift(1) * data["Returns"]
data["Strategy_Cumulative"] = (1 + data["Strategy_Return"].fillna(0)).cumprod()

strategy_value = float(investment * data["Strategy_Cumulative"].iloc[-1])
strategy_profit = strategy_value - investment

# ----------------------------
# Recommendation Display
# ----------------------------
if recommendation == "BUY":
    st.success(f"Recommendation: {recommendation}\n\nReason: {reason}")
elif recommendation == "SELL":
    st.error(f"Recommendation: {recommendation}\n\nReason: {reason}")
else:
    st.warning(f"Recommendation: {recommendation}\n\nReason: {reason}")

# ----------------------------
# Charts
# ----------------------------
st.markdown("## 📈 Charts")

fig1, ax1 = plt.subplots(figsize=(12,5))
ax1.plot(data.index, data["Close"], label="Price")
ax1.plot(data.index, data["MA20"], label="MA20")
ax1.plot(data.index, data["MA50"], label="MA50")
ax1.set_title(f"{symbol} — Price & Moving Averages")
ax1.set_xlabel("Date")
ax1.set_ylabel("Price (USD)")
ax1.legend()
st.pyplot(fig1)

fig2, ax2 = plt.subplots(figsize=(12,5))
ax2.plot(data.index, data["Portfolio_Value"], label="Buy & Hold")
ax2.plot(data.index, investment * data["Strategy_Cumulative"], label="CryptoMate Strategy")
ax2.set_title("Performance Comparison")
ax2.set_xlabel("Date")
ax2.set_ylabel("Value (USD)")
ax2.legend()
st.pyplot(fig2)

fig3, ax3 = plt.subplots(figsize=(12,4))
ax3.plot(data.index, data["RSI"], label="RSI")
ax3.axhline(30, linestyle="--", linewidth=1, label="30")
ax3.axhline(70, linestyle="--", linewidth=1, label="70")
ax3.set_title("RSI Indicator")
ax3.set_xlabel("Date")
ax3.set_ylabel("RSI")
ax3.legend()
st.pyplot(fig3)

# ----------------------------
# Simulation Summary
# ----------------------------
st.markdown("## 💰 Investment Simulation")
st.write(f"Initial Investment: ${investment:,.2f}")
st.write(f"Buy & Hold Final Value: ${final_value:,.2f} | P/L: ${profit_loss:,.2f}")
st.write(f"Strategy Final Value: ${strategy_value:,.2f} | P/L: ${strategy_profit:,.2f}")

st.markdown("---")

# ----------------------------
# 3 Leading Coins Suggestion
# ----------------------------
st.markdown("## ⭐ Three Leading Coins to Study")

leading_coins = [
("Bitcoin (BTC)", "The oldest and most widely adopted cryptocurrency. Often considered the market benchmark."),
("Ethereum (ETH)", "Known for smart contracts and decentralized applications. Strong ecosystem adoption."),
("Solana (SOL)", "Recognized for high speed and relatively low transaction costs.")
]

for coin, explanation in leading_coins:
    st.write(f"**• {coin}:** {explanation}")
