
import streamlit as st
import pandas as pd
import requests
import time

BASE_URL = "https://openapi.okx.com"

st.set_page_config(
    page_title="Top Hunter",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 TOP HUNTER")
st.subheader("Crypto Futures Early-Entry Scanner")
st.caption("OKX USDT Perpetual Futures | 15-minute analysis")

@st.cache_data(ttl=60)
def get_json(path, params):
    response = requests.get(
        BASE_URL + path,
        params=params,
        timeout=20,
        headers={"User-Agent": "TopHunter/1.0"}
    )
    response.raise_for_status()
    result = response.json()

    if result.get("code") != "0":
        raise RuntimeError(result.get("msg", "OKX API error"))

    return result["data"]


@st.cache_data(ttl=60)
def get_market():

    instruments = get_json(
        "/api/v5/public/instruments",
        {"instType": "SWAP"}
    )

    symbols = {
        item["instId"]
        for item in instruments
        if item.get("state") == "live"
        and item.get("settleCcy") == "USDT"
        and item.get("instId", "").endswith("-USDT-SWAP")
        and not item.get("instId", "").startswith(
            ("BTC-", "ETH-")
        )
    }

    tickers = get_json(
        "/api/v5/market/tickers",
        {"instType": "SWAP"}
    )

    market = [
        item for item in tickers
        if item["instId"] in symbols
    ]

    market.sort(
        key=lambda x: float(
            x.get("volCcy24h") or 0
        ),
        reverse=True
    )

    return market


def analyze(symbol):

    candles = get_json(
        "/api/v5/market/candles",
        {
            "instId": symbol,
            "bar": "15m",
            "limit": "100"
        }
    )

    if not candles:
        raise ValueError("No candles")

    candles = [
        row for row in candles
        if len(row) >= 9 and row[8] == "1"
    ]

    candles.reverse()

    if len(candles) < 30:
        raise ValueError("Insufficient completed candles")

    df = pd.DataFrame(
        candles,
        columns=[
            "time", "open", "high", "low",
            "close", "volume", "volCcy",
            "volCcyQuote", "confirm"
        ]
    )

    for col in [
        "open", "high", "low", "close",
        "volCcyQuote"
    ]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    close = df["close"]
    volume = df["volCcyQuote"]

    ema9 = close.ewm(
        span=9, adjust=False
    ).mean()

    ema21 = close.ewm(
        span=21, adjust=False
    ).mean()

    delta = close.diff()

    gain = delta.clip(lower=0).ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    loss = -delta.clip(upper=0).ewm(
        alpha=1/14,
        adjust=False,
        min_periods=14
    ).mean()

    rs = gain / loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    i = -1

    price = close.iloc[i]
    previous = close.iloc[i-1]

    current_rsi = rsi.iloc[i]

    avg_volume = volume.iloc[-21:-1].mean()

    volume_ratio = (
        volume.iloc[i] / avg_volume
        if avg_volume > 0 else 0
    )

    price_change = (
        (price / previous) - 1
    ) * 100

    score = 0

    if price < ema9.iloc[i]:
        score += 25

    if ema9.iloc[i] < ema21.iloc[i]:
        score += 25

    if pd.notna(current_rsi) and 35 <= current_rsi <= 60:
        score += 20

    if price_change < 0:
        score += 15

    if volume_ratio >= 1.3:
        score += 15

    return {
        "Pair": symbol,
        "Price": price,
        "RSI": round(current_rsi, 1),
        "Volume Ratio": round(volume_ratio, 2),
        "15m Change %": round(price_change, 2),
        "Score": score
    }


st.sidebar.header("Scanner Settings")

scan_limit = st.sidebar.slider(
    "Pairs to scan",
    min_value=20,
    max_value=100,
    value=40,
    step=10
)

st.sidebar.info(
    "USDT perpetuals only. BTC and ETH excluded."
)

if st.button("🔎 RUN TOP HUNTER", type="primary"):

    try:
        market = get_market()
        selected = market[:scan_limit]

        results = []
        failures = 0

        progress = st.progress(0)
        status = st.empty()

        for i, ticker in enumerate(selected):

            symbol = ticker["instId"]

            status.write(
                f"Scanning {symbol} "
                f"({i+1}/{len(selected)})"
            )

            try:
                results.append(analyze(symbol))
            except Exception:
                failures += 1

            progress.progress(
                (i + 1) / len(selected)
            )

            time.sleep(0.12)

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

            col1, col2, col3 = st.columns(3)

            col1.metric("Pairs scanned", len(results))
            col2.metric("Short candidates", len(signals))
            col3.metric("Scan errors", failures)

            st.subheader("🎯 Top Short Opportunities")

            if not signals.empty:

                st.dataframe(
                    signals,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info(
                    "No qualifying short setups currently."
                )

            st.subheader("Full Market Scan")

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.error(
                "No pairs could be analyzed. "
                "Please try again."
            )

    except Exception as e:
        st.error(f"Scanner error: {e}")


st.divider()

st.caption(
    "TOP HUNTER v2.0 | Experimental screening tool. "
    "Signals require independent verification."
)
