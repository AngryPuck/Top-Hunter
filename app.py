
import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime

st.set_page_config(page_title="Top Hunter 2.5", layout="wide")

# =========================
# SETTINGS
# =========================

BASE_URL = "https://openapi.okx.com"
BAR = "15m"
CANDLE_LIMIT = 300
MAX_HOLD_BARS = 96

TARGET_PCT = 2.0
STOP_LIMITS = [0.75, 1.0, 1.25, 1.5]

DEFAULT_MARKETS = 40
HISTORY_MATCHES = 50

# =========================
# OKX DATA
# =========================

def get_json(path, params=None):
    url = BASE_URL + path
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    result = response.json()

    if str(result.get("code")) != "0":
        raise Exception(result.get("msg", "OKX API error"))

    return result.get("data", [])


@st.cache_data(ttl=60)
def get_markets():
    instruments = get_json(
        "/api/v5/public/instruments",
        {"instType": "SWAP"}
    )

    tickers = get_json(
        "/api/v5/market/tickers",
        {"instType": "SWAP"}
    )

    ticker_map = {x["instId"]: x for x in tickers}
    markets = []

    for item in instruments:
        symbol = item.get("instId", "")

        if not symbol.endswith("-USDT-SWAP"):
            continue

        if item.get("state") != "live":
            continue

        if "BTC" in symbol or "ETH" in symbol:
            continue

        ticker = ticker_map.get(symbol)

        if not ticker:
            continue

        try:
            price = float(ticker.get("last", 0))
            volume = float(ticker.get("volCcy24h", 0))

            if price <= 0 or volume <= 0:
                continue

            markets.append({
                "symbol": symbol,
                "price": price,
                "volume": volume
            })

        except (ValueError, TypeError):
            continue

    markets.sort(key=lambda x: x["volume"], reverse=True)
    return markets


@st.cache_data(ttl=60)
def get_candles(symbol):
    rows = get_json(
        "/api/v5/market/candles",
        {
            "instId": symbol,
            "bar": BAR,
            "limit": str(CANDLE_LIMIT)
        }
    )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(
        rows,
        columns=[
            "timestamp", "open", "high", "low",
            "close", "volume", "volCcy",
            "volCcyQuote", "confirm"
        ]
    )

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["timestamp"] = pd.to_numeric(
        df["timestamp"], errors="coerce"
    )

    # Only use completed candles.
    df = df[df["confirm"].astype(str) == "1"].copy()

    df = df.dropna(subset=["close", "high", "low", "open"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


# =========================
# INDICATORS
# =========================

def add_indicators(df):
    data = df.copy()

    data["ema9"] = data["close"].ewm(
        span=9, adjust=False
    ).mean()

    data["ema21"] = data["close"].ewm(
        span=21, adjust=False
    ).mean()

    delta = data["close"].diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(14).mean()
    avg_loss = losses.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    data["rsi"] = 100 - (100 / (1 + rs))
    data["rsi"] = data["rsi"].fillna(50)

    data["change_15m"] = (
        data["close"].pct_change() * 100
    )

    data["previous_high"] = (
        data["high"].shift(1).rolling(20).max()
    )

    data["average_volume"] = (
        data["volume"].shift(1).rolling(20).mean()
    )

    data["volume_ratio"] = (
        data["volume"] /
        data["average_volume"].replace(0, np.nan)
    )

    data["resistance_gap"] = (
        (data["previous_high"] - data["close"])
        / data["previous_high"] * 100
    )

    data["ema9_distance"] = (
        (data["close"] - data["ema9"])
        / data["ema9"] * 100
    )

    return data.replace([np.inf, -np.inf], np.nan)


# =========================
# EARLY SHORT CONDITIONS
# =========================

def is_early_signal(row):
    values = [
        row.get("ema9"),
        row.get("ema21"),
        row.get("close"),
        row.get("rsi"),
        row.get("resistance_gap"),
        row.get("ema9_distance"),
        row.get("change_15m")
    ]

    if any(pd.isna(x) for x in values):
        return False

    return (
        row["ema9"] < row["ema21"]
        and row["close"] < row["ema21"]
        and 38 <= row["rsi"] <= 62
        and 0.5 <= row["resistance_gap"] <= 4
        and abs(row["ema9_distance"]) <= 1.5
        and -1.8 <= row["change_15m"] <= 0.5
    )


# =========================
# HISTORICAL TRADE TEST
# =========================

def test_trade(signal, stop_pct):
    data = signal["data"]
    entry_index = signal["entry_index"]
    entry_price = signal["entry_price"]

    stop_price = entry_price * (1 + stop_pct / 100)
    target_price = entry_price * (1 - TARGET_PCT / 100)

    max_adverse = 0
    max_favourable = 0

    outcome = "TIMEOUT"
    duration = MAX_HOLD_BARS * 15

    end_index = min(
        entry_index + MAX_HOLD_BARS,
        len(data)
    )

    for j in range(entry_index, end_index):
        candle = data.iloc[j]

        adverse = (
            (candle["high"] - entry_price)
            / entry_price * 100
        )

        favourable = (
            (entry_price - candle["low"])
            / entry_price * 100
        )

        max_adverse = max(max_adverse, adverse)
        max_favourable = max(max_favourable, favourable)

        stop_hit = candle["high"] >= stop_price
        target_hit = candle["low"] <= target_price

        # Conservative rule: stop first if both are touched.
        if stop_hit:
            outcome = "STOP"
            duration = (j - entry_index + 1) * 15
            break

        if target_hit:
            outcome = "TARGET"
            duration = (j - entry_index + 1) * 15
            break

    return {
        "outcome": outcome,
        "max_adverse": max_adverse,
        "max_favourable": max_favourable,
        "duration": duration
    }


# =========================
# HISTORICAL SIGNALS
# =========================

def find_historical_signals(symbol, df):
    data = add_indicators(df)
    signals = []

    if len(data) <= MAX_HOLD_BARS + 25:
        return signals

    for i in range(25, len(data) - MAX_HOLD_BARS):
        row = data.iloc[i]

        if not is_early_signal(row):
            continue

        entry_index = i + 1
        entry_price = float(data.iloc[entry_index]["open"])

        if entry_price <= 0:
            continue

        signal = {
            "symbol": symbol,
            "entry_index": entry_index,
            "entry_price": entry_price,
            "rsi": float(row["rsi"]),
            "volume_ratio": float(row["volume_ratio"]),
            "resistance_gap": float(row["resistance_gap"]),
            "change_15m": float(row["change_15m"]),
            "data": data
        }

        signals.append(signal)

    return signals


# =========================
# HISTORICAL QUALITY MATCHING
# =========================

def signal_distance(live, historical):
    """
    Compare the live setup with historical setups.
    Lower distance means a closer match.
    """

    rsi_distance = abs(
        live["RSI"] - historical["rsi"]
    ) / 12

    live_volume = max(live["Volume Ratio"], 0.05)
    historical_volume = max(
        historical["volume_ratio"], 0.05
    )

    volume_distance = abs(
        np.log(live_volume / historical_volume)
    )

    resistance_distance = abs(
        live["Resistance Gap %"]
        - historical["resistance_gap"]
    ) / 1.5

    momentum_distance = abs(
        live["15m Change %"]
        - historical["change_15m"]
    ) / 1.0

    return (
        rsi_distance * 0.25
        + volume_distance * 0.25
        + resistance_distance * 0.30
        + momentum_distance * 0.20
    )


def build_historical_results(signals):
    results = []

    for signal in signals:
        trade = test_trade(signal, 1.0)

        results.append({
            "symbol": signal["symbol"],
            "rsi": signal["rsi"],
            "volume_ratio": signal["volume_ratio"],
            "resistance_gap": signal["resistance_gap"],
            "change_15m": signal["change_15m"],
            "outcome": trade["outcome"],
            "max_adverse": trade["max_adverse"],
            "max_favourable": trade["max_favourable"],
            "duration": trade["duration"]
        })

    return results


def historical_match(live, history):
    if not history:
        return {
            "match_rate": 0,
            "match_count": 0,
            "quality_score": 0,
            "average_adverse": 0,
            "average_duration": 0,
            "rating": "UNRATED"
        }

    matches = []

    for item in history:
        distance = signal_distance(live, item)
        matches.append((distance, item))

    matches.sort(key=lambda x: x[0])
    matches = matches[:HISTORY_MATCHES]

    if not matches:
        return {
            "match_rate": 0,
            "match_count": 0,
            "quality_score": 0,
            "average_adverse": 0,
            "average_duration": 0,
            "rating": "UNRATED"
        }

    # Closer historical setups receive more weight.
    weights = []
    wins = []
    adverse = []
    durations = []

    for distance, item in matches:
        weight = np.exp(-distance)

        weights.append(weight)
        wins.append(
            1 if item["outcome"] == "TARGET" else 0
        )
        adverse.append(item["max_adverse"])
        durations.append(item["duration"])

    weights = np.array(weights)
    wins = np.array(wins)

    local_rate = (
        np.sum(weights * wins) / np.sum(weights)
    ) * 100

    # Require a reasonable sample before trusting the match.
    reliability = min(1.0, len(matches) / 40)

    # Shrink small samples toward the overall 28% baseline.
    adjusted_rate = (
        local_rate * reliability
        + 28.0 * (1 - reliability)
    )

    average_adverse = float(
        np.average(adverse, weights=weights)
    )

    average_duration = float(
        np.average(durations, weights=weights)
    )

    # Quality score rewards historical success and penalizes
    # setups associated with larger adverse movement.
    quality_score = (
        adjusted_rate
        - max(0, average_adverse - 1.0) * 5
    )

    if len(matches) >= 20 and adjusted_rate >= 35:
        rating = "A"
    elif len(matches) >= 15 and adjusted_rate >= 28:
        rating = "B"
    else:
        rating = "C"

    return {
        "match_rate": round(adjusted_rate, 1),
        "match_count": len(matches),
        "quality_score": round(quality_score, 1),
        "average_adverse": round(average_adverse, 2),
        "average_duration": round(average_duration),
        "rating": rating
    }


# =========================
# LIVE MARKET ANALYSIS
# =========================

def analyze_market(symbol, df):
    data = add_indicators(df)

    if len(data) < 30:
        return None

    row = data.iloc[-1]

    required = [
        "rsi", "volume_ratio", "resistance_gap",
        "ema9_distance", "change_15m"
    ]

    if any(pd.isna(row[x]) for x in required):
        return None

    if row["ema9"] < row["ema21"] and row["close"] < row["ema21"]:
        if is_early_signal(row):
            setup = "EARLY SHORT"
        else:
            setup = "DEVELOPING"
    elif row["close"] < row["ema21"]:
        setup = "LATE"
    else:
        setup = "WATCH"

    trend_score = 0

    if row["ema9"] < row["ema21"]:
        trend_score += 30

    if row["close"] < row["ema21"]:
        trend_score += 20

    rsi_score = max(
        0, 25 - abs(row["rsi"] - 48) * 0.8
    )

    volume_score = min(
        15, max(0, row["volume_ratio"] * 5)
    )

    entry_score = round(
        min(100, trend_score + rsi_score + volume_score)
    )

    return {
        "Pair": symbol,
        "Price": float(row["close"]),
        "RSI": round(float(row["rsi"]), 1),
        "Volume Ratio": round(float(row["volume_ratio"]), 2),
        "15m Change %": round(float(row["change_15m"]), 2),
        "Entry Score": entry_score,
        "Resistance Gap %": round(float(row["resistance_gap"]), 2),
        "EMA9 Distance %": round(float(row["ema9_distance"]), 2),
        "Setup": setup
    }


# =========================
# BACKTEST SUMMARY
# =========================

def summarize_backtest(signals, stop_pct):
    outcomes = []
    for signal in signals:
        outcomes.append(test_trade(signal, stop_pct))

    if not outcomes:
        return None

    targets = sum(
        x["outcome"] == "TARGET" for x in outcomes
    )

    stops = sum(
        x["outcome"] == "STOP" for x in outcomes
    )

    timeouts = sum(
        x["outcome"] == "TIMEOUT" for x in outcomes
    )

    return {
        "Stop %": stop_pct,
        "Signals": len(outcomes),
        "Targets": targets,
        "Stops": stops,
        "Timeouts": timeouts,
        "Target Rate %": round(
            targets / len(outcomes) * 100, 1
        ),
        "Avg Adverse %": round(
            np.mean([x["max_adverse"] for x in outcomes]), 2
        ),
        "Avg Favourable %": round(
            np.mean([x["max_favourable"] for x in outcomes]), 2
        ),
        "Avg Duration (min)": round(
            np.mean([x["duration"] for x in outcomes])
        )
    }


# =========================
# USER INTERFACE
# =========================

st.title("Top Hunter 2.5")
st.caption(
    "OKX USDT perpetual scanner | Historical quality ranking"
)

st.info(
    "Historical matching is a ranking aid, not a prediction "
    "or guarantee. Backtests exclude trading fees, slippage "
    "and funding costs."
)

market_count = st.slider(
    "Markets to scan",
    min_value=20,
    max_value=100,
    value=DEFAULT_MARKETS,
    step=5
)

if st.button("RUN TOP HUNTER", type="primary"):
    st.cache_data.clear()

    live_results = []
    all_signals = []
    errors = []

    progress = st.progress(0)
    status = st.empty()

    try:
        markets = get_markets()
        markets = markets[:market_count]

        if not markets:
            st.error("No eligible USDT markets returned.")
            st.stop()

        for index, market in enumerate(markets):
            symbol = market["symbol"]

            status.write(
                f"Scanning {symbol} ({index + 1}/{len(markets)})"
            )

            try:
                candles = get_candles(symbol)

                if candles.empty:
                    continue

                live = analyze_market(symbol, candles)

                if live:
                    live_results.append(live)

                signals = find_historical_signals(
                    symbol, candles
                )

                all_signals.extend(signals)

            except Exception as error:
                errors.append(f"{symbol}: {error}")

            progress.progress(
                (index + 1) / len(markets)
            )

        status.write("Building historical quality rankings...")

        history = build_historical_results(all_signals)

        for live in live_results:
            if live["Setup"] == "EARLY SHORT":
                match = historical_match(live, history)
            else:
                match = {
                    "match_rate": 0,
                    "match_count": 0,
                    "quality_score": 0,
                    "average_adverse": 0,
                    "average_duration": 0,
                    "rating": "—"
                }

            live["Historical Match %"] = match["match_rate"]
            live["Matched Trades"] = match["match_count"]
            live["Historical Quality"] = match["quality_score"]
            live["Matched Avg Adverse %"] = match["average_adverse"]
            live["Matched Avg Duration"] = match["average_duration"]
            live["Rating"] = match["rating"]

        st.session_state["live_results"] = live_results
        st.session_state["historical_signals"] = all_signals
        st.session_state["historical_results"] = history
        st.session_state["scan_errors"] = errors

        status.success("Scan completed.")

    except Exception as error:
        st.error(f"Scanner error: {error}")


# =========================
# DISPLAY RESULTS
# =========================

if "live_results" in st.session_state:
    results = st.session_state["live_results"]
    signals = st.session_state["historical_signals"]
    history = st.session_state["historical_results"]

    df_results = pd.DataFrame(results)

    early = df_results[
        df_results["Setup"] == "EARLY SHORT"
    ] if not df_results.empty else pd.DataFrame()

    shortlist = early[
        early["Rating"].isin(["A", "B"])
    ].copy() if not early.empty else pd.DataFrame()

    if not shortlist.empty:
        shortlist = shortlist.sort_values(
            ["Historical Quality", "Historical Match %"],
            ascending=False
        )

    st.subheader("Live Market Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Markets Analyzed", len(df_results))
    col2.metric("Early Shorts", len(early))
    col3.metric("Copy Shortlist", len(shortlist))
    col4.metric("Historical Signals", len(signals))

    st.subheader("Historical Copy Trading Shortlist")

    if shortlist.empty:
        st.warning(
            "No candidates currently meet the historical "
            "quality requirements."
        )
    else:
        columns = [
            "Pair", "Price", "Rating",
            "Historical Quality", "Historical Match %",
            "Matched Trades", "Matched Avg Adverse %",
            "Matched Avg Duration", "RSI",
            "Volume Ratio", "Resistance Gap %",
            "15m Change %"
        ]

        st.dataframe(
            shortlist[columns],
            use_container_width=True,
            hide_index=True
        )

    st.subheader("All Early Short Candidates")

    if not early.empty:
        st.dataframe(
            early.sort_values(
                "Historical Quality", ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

    st.subheader("All Market Results")

    if not df_results.empty:
        st.dataframe(
            df_results,
            use_container_width=True,
            hide_index=True
        )

    st.download_button(
        "Download Market Results CSV",
        df_results.to_csv(index=False),
        file_name="top_hunter_market_results.csv",
        mime="text/csv"
    )

    st.subheader("Historical Backtest")

    backtest_rows = []

    for stop in STOP_LIMITS:
        summary = summarize_backtest(signals, stop)

        if summary:
            backtest_rows.append(summary)

    if backtest_rows:
        st.dataframe(
            pd.DataFrame(backtest_rows),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Historical matching uses the 1.0% stop and 2.0% target. "
        "The A/B/C rating requires a minimum number of similar "
        "historical setups. Historical results are not guaranteed "
        "to repeat."
    )

    errors = st.session_state.get("scan_errors", [])

    if errors:
        with st.expander("API issues"):
            for error in errors:
                st.write(error)
