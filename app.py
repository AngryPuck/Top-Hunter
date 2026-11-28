
import streamlit as st
import pandas as pd
import requests
import time

BASE_URL = "https://api.bytick.com"

st.set_page_config(
    page_title="Top Hunter",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 TOP HUNTER")
st.subheader("Crypto Futures Early-Entry Scanner")
st.caption("Bybit USDT Perpetual Market Data")

def bybit_get(path, params):
    response = requests.get(
        BASE_URL + path,
        params=params,
        timeout=20
    )
    response.raise_for_status()
    data = response.json()

    if data.get("retCode") != 0:
        raise RuntimeError(data.get("retMsg", "Bybit API error"))

    return data["result"]


@st.cache_data(ttl=60)
def get_market():
    instruments = []
    cursor = None

    while True:
        params = {
            "category": "linear",
            "limit": 1000,
            "status": "Trading"
        }

        if cursor:
            params["cursor"] = cursor

        result = bybit_get(
            "/v5/market/instruments-info",
            params
        )

        instruments.extend(result["list"])
        cursor = result.get("nextPageCursor")

        if not cursor:
            break

    symbols = {
        item["symbol"]
        for item in instruments
        if item.get("contractType") == "LinearPerpetual"
        and item.get("status") == "Trading"
        and item.get("quoteCoin") == "USDT"
        and item.get("settleCoin") == "USDT"
        and item.get("baseCoin") not in ["BTC", "ETH"]
    }

    result = bybit_get(
        "/v5/market/tickers",
        {"category": "linear"}
    )

    tickers = [
        ticker for ticker in result["list"]
        if ticker["symbol"] in symbols
    ]

    tickers.sort(
        key=lambda x: float(x["turnover24h"]),
        reverse=True
    )

    return tickers


def analyze(symbol):
    result = bybit_get(
        "/v5/market/kline",
        {
            "category": "linear",
            "symbol": symbol,
            "interval": "15",
            "limit": 50
        }
    )

    rows = result["list"]

    if len(rows) < 25:
        raise ValueError("Insufficient candle data")

    rows.reverse()

    df = pd.DataFrame(
        rows,
        columns=[
            "time", "open", "high",
            "low", "close", "volume", "turnover"
        ]
    )

    for column in ["close", "volume"]:
        df[column] = df[column].astype(float)

    close = df["close"]
    volume = df["volume"]

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()

    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    i = -2

    current = close.iloc[i]
    previous = close.iloc[i - 1]

    current_rsi = rsi.iloc[i]
    current_ema9 = ema9.iloc[i]
    current_ema21 = ema21.iloc[i]

    avg_volume = volume.iloc[-22:-2].mean()

    volume_ratio = (
        volume.iloc[i] / avg_volume
        if avg_volume > 0 else 0
    )

    price_change = (
        current / previous - 1
    ) * 100

    score = 0

    if current < current_ema9:
        score += 25

    if current_ema9 < current_ema21:
        score += 25

    if pd.notna(current_rsi) and 35 <= current_rsi <= 60:
        score += 20

    if price_change < 0:
        score += 15

    if volume_ratio >= 1.3:
        score += 15

    return {
        "Pair": symbol,
        "Price": current,
        "RSI": round(current_rsi, 1),
        "Volume Ratio": round(volume_ratio, 2),
        "15m Change %": round(price_change, 2),
        "Score": score
    }


st.sidebar.header("Scanner Settings")

scan_limit = st.sidebar.slider(
    "Number of pairs to scan",
    20, 100, 40, 10
)

st.sidebar.info(
    "USDT perpetuals only. BTC and ETH excluded."
)

if st.button("🔎 RUN TOP HUNTER", type="primary"):

    try:
        market = get_market()
        selected = market[:scan_limit]

        results = []
        progress = st.progress(0)
        status = st.empty()

        for i, ticker in enumerate(selected):
            symbol = ticker["symbol"]

            status.write(
                f"Scanning {symbol} ({i+1}/{len(selected)})"
            )

            try:
                results.append(analyze(symbol))
            except Exception:
                pass

            progress.progress((i + 1) / len(selected))
            time.sleep(0.15)

        progress.empty()
        status.empty()

        if results:
            df = pd.DataFrame(results)

            df = df.sort_values(
                "Score",
                ascending=False
            )

            signals = df[
                (df["Score"] >= 60)
                & (df["15m Change %"] < 0)
            ]

            st.success(
                f"Successfully scanned {len(results)} pairs"
            )

            st.metric(
                "Potential short setups",
                len(signals)
            )

            st.subheader("🎯 Top Short Opportunities")

            if not signals.empty:
                st.dataframe(
                    signals,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No qualifying setups right now.")

            st.subheader("Full Market Scan")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning(
                "No market data returned. Try again shortly."
            )

    except Exception as e:
        st.error(f"Scanner error: {e}")

st.divider()

st.caption(
    "TOP HUNTER v1.1 | Experimental signals. "
    "No automatic trading."
)
