
import streamlit as st
import pandas as pd
import requests
import time

st.set_page_config(
    page_title="Top Hunter",
    page_icon="🎯",
    layout="wide"
)

BASE_URL = "https://fapi.binance.com"

st.title("🎯 TOP HUNTER")
st.subheader("Crypto Futures Short-Entry Scanner")

st.caption("Live Binance USDT Perpetual Futures | Early-entry detection")

@st.cache_data(ttl=60)
def get_market():
    url = BASE_URL + "/fapi/v1/exchangeInfo"
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    info = response.json()

    symbols = [
        s["symbol"] for s in info["symbols"]
        if s["status"] == "TRADING"
        and s["contractType"] == "PERPETUAL"
        and s["quoteAsset"] == "USDT"
        and s["baseAsset"] not in ["BTC", "ETH"]
    ]

    response = requests.get(
        BASE_URL + "/fapi/v1/ticker/24hr",
        timeout=20
    )
    response.raise_for_status()

    tickers = response.json()

    data = [
        t for t in tickers
        if t["symbol"] in symbols
    ]

    data.sort(
        key=lambda x: float(x["quoteVolume"]),
        reverse=True
    )

    return data


def analyze(symbol):
    response = requests.get(
        BASE_URL + "/fapi/v1/klines",
        params={
            "symbol": symbol,
            "interval": "15m",
            "limit": 50
        },
        timeout=12
    )
    response.raise_for_status()

    df = pd.DataFrame(response.json())

    df["close"] = df[4].astype(float)
    df["volume"] = df[5].astype(float)

    close = df["close"]
    volume = df["volume"]

    ema9 = close.ewm(span=9).mean()
    ema21 = close.ewm(span=21).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()

    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    # Use last completed candle
    i = -2

    current = close.iloc[i]
    previous = close.iloc[i - 1]

    current_rsi = rsi.iloc[i]
    current_ema9 = ema9.iloc[i]
    current_ema21 = ema21.iloc[i]

    avg_volume = volume.iloc[-22:-2].mean()
    volume_ratio = volume.iloc[i] / avg_volume if avg_volume else 0

    price_change = (
        (current / previous) - 1
    ) * 100

    score = 0

    if current < current_ema9:
        score += 25

    if current_ema9 < current_ema21:
        score += 25

    if 35 <= current_rsi <= 60:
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
    "Short-entry detection only. "
    "BTC and ETH are excluded."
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
                result = analyze(symbol)
                results.append(result)
            except Exception:
                pass

            progress.progress((i + 1) / len(selected))
            time.sleep(0.05)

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
                f"Scanned {len(results)} trading pairs"
            )

            st.metric(
                "Potential short setups",
                len(signals)
            )

            st.subheader("🎯 Highest-Ranked Short Opportunities")

            if len(signals):
                st.dataframe(
                    signals,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No qualifying short setups right now.")

            st.subheader("Full Market Scan")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning("No market data returned.")

    except Exception as e:
        st.error(f"Scanner error: {e}")

st.divider()

st.caption(
    "Top Hunter v1.0 | Experimental signals, "
    "not financial advice. Always verify entries and risk."
)
