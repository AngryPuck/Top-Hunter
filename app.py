
import streamlit as st
import pandas as pd
import numpy as np
import requests
import time

BASE_URL = "https://openapi.okx.com"

st.set_page_config(
    page_title="Top Hunter",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 TOP HUNTER")
st.caption("Version 2.1 — Early Entry Detection")
st.write("USDT perpetual futures scanner | Short opportunities")

st.info(
    "Experimental screening tool. Signals are candidates for further "
    "review, not guaranteed trading opportunities."
)


def get_json(endpoint, params=None):
    url = BASE_URL + endpoint
    response = requests.get(
        url,
        params=params,
        timeout=15,
        headers={"User-Agent": "TopHunter/2.1"}
    )
    response.raise_for_status()
    data = response.json()

    if data.get("code") != "0":
        raise Exception(data.get("msg", "OKX API error"))

    return data.get("data", [])


def get_market():
    instruments = get_json(
        "/api/v5/public/instruments",
        {"instType": "SWAP"}
    )

    tickers = get_json(
        "/api/v5/market/tickers",
        {"instType": "SWAP"}
    )

    ticker_map = {
        item["instId"]: item
        for item in tickers
    }

    markets = []

    for instrument in instruments:
        symbol = instrument.get("instId", "")

        if instrument.get("state") != "live":
            continue

        if instrument.get("settleCcy") != "USDT":
            continue

        if not symbol.endswith("-USDT-SWAP"):
            continue

        base = symbol.split("-")[0]

        if base in ["BTC", "ETH"]:
            continue

        ticker = ticker_map.get(symbol)

        if not ticker:
            continue

        try:
            volume = float(ticker.get("volCcy24h", 0))
            price = float(ticker.get("last", 0))

            if price > 0:
                markets.append({
                    "symbol": symbol,
                    "price": price,
                    "volume": volume
                })

        except (ValueError, TypeError):
            continue

    markets.sort(
        key=lambda x: x["volume"],
        reverse=True
    )

    return markets


def calculate_rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    return rsi.fillna(50)


def analyze(symbol):
    candles = get_json(
        "/api/v5/market/candles",
        {
            "instId": symbol,
            "bar": "15m",
            "limit": "100"
        }
    )

    if len(candles) < 40:
        return None

    df = pd.DataFrame(
        candles,
        columns=[
            "time", "open", "high", "low",
            "close", "volume", "vol_currency",
            "vol_quote", "confirm"
        ]
    )

    for column in [
        "open", "high", "low", "close", "volume"
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df[df["confirm"] == "1"].copy()
    df = df.sort_values("time").reset_index(drop=True)

    if len(df) < 30:
        return None

    close = df["close"]
    high = df["high"]

    df["ema9"] = close.ewm(
        span=9,
        adjust=False
    ).mean()

    df["ema21"] = close.ewm(
        span=21,
        adjust=False
    ).mean()

    df["rsi"] = calculate_rsi(close)

    latest = df.iloc[-1]
    previous = df.iloc[-2]

    price = float(latest["close"])
    ema9 = float(latest["ema9"])
    ema21 = float(latest["ema21"])
    rsi = float(latest["rsi"])

    if price <= 0:
        return None

    change_15m = (
        (price / float(previous["close"])) - 1
    ) * 100

    previous_volume = df["volume"].iloc[-21:-1].mean()

    volume_ratio = (
        float(latest["volume"]) / previous_volume
        if previous_volume > 0 else 0
    )

    recent_high = float(
        high.iloc[-21:-1].max()
    )

    drop_from_high = (
        (price / recent_high) - 1
    ) * 100 if recent_high > 0 else 0

    ema_distance = (
        (price / ema9) - 1
    ) * 100 if ema9 > 0 else 0

    bearish_trend = (
        ema9 < ema21 and price < ema21
    )

    # Original bearish candidate score
    original_score = 0

    if price < ema9:
        original_score += 25

    if ema9 < ema21:
        original_score += 25

    if 35 <= rsi <= 60:
        original_score += 20

    if change_15m < 0:
        original_score += 15

    if volume_ratio >= 1.3:
        original_score += 15

    # New entry-quality score
    entry_score = 0

    if ema9 < ema21:
        entry_score += 15

    if price < ema21:
        entry_score += 15

    if 40 <= rsi <= 58:
        entry_score += 20
    elif 35 <= rsi <= 65:
        entry_score += 12

    if -1.2 <= change_15m <= -0.1:
        entry_score += 15
    elif -2.0 <= change_15m < 0:
        entry_score += 8

    if volume_ratio >= 1.5:
        entry_score += 15
    elif volume_ratio >= 1.2:
        entry_score += 10

    if abs(ema_distance) <= 0.8:
        entry_score += 20
    elif abs(ema_distance) <= 1.5:
        entry_score += 12

    # Early / late classification
    late_reasons = []

    if rsi < 32:
        late_reasons.append("Oversold RSI")

    if change_15m <= -2.5:
        late_reasons.append("Sharp 15m drop")

    if drop_from_high <= -5:
        late_reasons.append("Far below recent high")

    if price < ema21 and (
        (price / ema21 - 1) * 100
    ) <= -2.5:
        late_reasons.append("Extended below EMA21")

    if late_reasons:
        classification = "LATE / EXTENDED"

    elif (
        bearish_trend
        and 38 <= rsi <= 62
        and -4 <= drop_from_high <= -0.5
        and abs(ema_distance) <= 1.5
        and -1.8 <= change_15m <= 0.5
    ):
        classification = "EARLY SHORT"

    elif bearish_trend:
        classification = "DEVELOPING"

    else:
        classification = "WATCH"

    return {
        "Pair": symbol,
        "Price": price,
        "RSI": round(rsi, 1),
        "Volume Ratio": round(volume_ratio, 2),
        "15m Change %": round(change_15m, 2),
        "Original Score": original_score,
        "Entry Score": entry_score,
        "Setup": classification,
        "From Recent High %": round(drop_from_high, 2),
        "EMA9 Distance %": round(ema_distance, 2),
        "Warning": ", ".join(late_reasons)
    }


# Scanner controls
st.subheader("Scanner Settings")

scan_limit = st.slider(
    "Number of markets to scan",
    min_value=20,
    max_value=100,
    value=40,
    step=10
)

run_scan = st.button(
    "🚀 RUN TOP HUNTER",
    type="primary",
    use_container_width=True
)

if run_scan:
    progress = st.progress(0)
    status = st.empty()

    try:
        status.write("Connecting to OKX...")
        markets = get_market()

        markets = markets[:scan_limit]

        results = []
        errors = 0

        total = len(markets)

        for i, market in enumerate(markets):
            symbol = market["symbol"]

            status.write(
                f"Scanning {symbol} ({i + 1}/{total})"
            )

            try:
                result = analyze(symbol)

                if result:
                    results.append(result)

            except Exception:
                errors += 1

            progress.progress(
                int((i + 1) / total * 100)
            )

            time.sleep(0.08)

        if not results:
            st.warning(
                "No results returned. Please try again."
            )

        else:
            df_results = pd.DataFrame(results)

            df_results = df_results.sort_values(
                ["Entry Score", "Original Score"],
                ascending=False
            ).reset_index(drop=True)

            early = df_results[
                df_results["Setup"] == "EARLY SHORT"
            ]

            developing = df_results[
                df_results["Setup"] == "DEVELOPING"
            ]

            late = df_results[
                df_results["Setup"] == "LATE / EXTENDED"
            ]

            st.success("Scan completed!")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Scanned", len(results))
            col2.metric("Early Shorts", len(early))
            col3.metric("Developing", len(developing))
            col4.metric("Late / Extended", len(late))

            if errors:
                st.caption(
                    f"{errors} markets could not be analyzed."
                )

            st.subheader("🏹 Best Early Short Opportunities")

            if len(early):
                st.dataframe(
                    early,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info(
                    "No early short setups found in this scan."
                )

            st.subheader("Developing Bearish Setups")

            if len(developing):
                st.dataframe(
                    developing,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.write("No developing setups.")

            st.subheader("Late / Extended — Be Careful")

            if len(late):
                st.dataframe(
                    late,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.write("No extended setups.")

            st.subheader("All Scanned Results")

            st.dataframe(
                df_results,
                use_container_width=True,
                hide_index=True
            )

            csv = df_results.to_csv(index=False)

            st.download_button(
                "Download Scan Results",
                data=csv,
                file_name="top_hunter_results.csv",
                mime="text/csv"
            )

            st.caption(
                "Entry Score is a screening score, not a probability "
                "of profit. Historical backtesting is the next step."
            )

    except Exception as e:
        st.error(f"Scanner error: {e}")

st.divider()

st.caption(
    "Top Hunter 2.1 | OKX public market data | "
    "15-minute completed candles | Screening only"
)
