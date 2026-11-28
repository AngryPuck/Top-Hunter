
import streamlit as st
import pandas as pd
import numpy as np
import requests

st.set_page_config(page_title="Top Hunter 2.6", layout="wide")

# =====================================
# SETTINGS
# =====================================

BASE_URL = "https://openapi.okx.com"
BAR = "15m"
CANDLE_LIMIT = 300
MAX_HOLD_BARS = 96

TARGET_PCT = 2.0
STOP_PCT = 1.0
STOP_LIMITS = [0.75, 1.0, 1.25, 1.5]

HISTORY_MATCHES = 50
BASELINE_HIT_RATE = 28.0

# =====================================
# OKX DATA
# =====================================

def get_json(path, params=None):
    response = requests.get(
        BASE_URL + path,
        params=params,
        timeout=20
    )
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

    markets.sort(
        key=lambda x: x["volume"],
        reverse=True
    )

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

    df = df[df["confirm"].astype(str) == "1"].copy()
    df = df.dropna(
        subset=["open", "high", "low", "close"]
    )

    return df.sort_values(
        "timestamp"
    ).reset_index(drop=True)


# =====================================
# INDICATORS
# =====================================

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
        data["volume"]
        / data["average_volume"].replace(0, np.nan)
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


# =====================================
# EARLY SHORT CONDITIONS
# =====================================

def is_early_signal(row):
    required = [
        "ema9", "ema21", "close", "rsi",
        "resistance_gap", "ema9_distance",
        "change_15m"
    ]

    if any(pd.isna(row.get(x)) for x in required):
        return False

    return (
        row["ema9"] < row["ema21"]
        and row["close"] < row["ema21"]
        and 38 <= row["rsi"] <= 62
        and 0.5 <= row["resistance_gap"] <= 4
        and abs(row["ema9_distance"]) <= 1.5
        and -1.8 <= row["change_15m"] <= 0.5
    )


# =====================================
# HISTORICAL TRADE TEST
# =====================================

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

        # Conservative assumption: stop first
        # if both levels are reached in one candle.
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


# =====================================
# HISTORICAL SIGNAL COLLECTION
# =====================================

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
        entry_price = float(
            data.iloc[entry_index]["open"]
        )

        if entry_price <= 0:
            continue

        signals.append({
            "symbol": symbol,
            "entry_index": entry_index,
            "entry_price": entry_price,
            "rsi": float(row["rsi"]),
            "volume_ratio": float(row["volume_ratio"]),
            "resistance_gap": float(row["resistance_gap"]),
            "change_15m": float(row["change_15m"]),
            "data": data
        })

    return signals


# =====================================
# HISTORICAL OUTCOME DATABASE
# =====================================

def build_historical_results(signals):
    results = []

    for signal in signals:
        trade = test_trade(signal, STOP_PCT)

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


# =====================================
# HISTORICAL MATCHING
# =====================================

def signal_distance(live, historical):
    rsi_distance = (
        abs(live["RSI"] - historical["rsi"]) / 12
    )

    live_volume = max(live["Volume Ratio"], 0.05)
    old_volume = max(historical["volume_ratio"], 0.05)

    volume_distance = abs(
        np.log(live_volume / old_volume)
    )

    resistance_distance = (
        abs(
            live["Resistance Gap %"]
            - historical["resistance_gap"]
        ) / 1.5
    )

    momentum_distance = (
        abs(
            live["15m Change %"]
            - historical["change_15m"]
        ) / 1.0
    )

    return (
        rsi_distance * 0.25
        + volume_distance * 0.25
        + resistance_distance * 0.30
        + momentum_distance * 0.20
    )


def historical_match(live, history):
    if not history:
        return None

    matches = []

    for item in history:
        distance = signal_distance(live, item)
        matches.append((distance, item))

    matches.sort(key=lambda x: x[0])
    matches = matches[:HISTORY_MATCHES]

    if not matches:
        return None

    weights = []
    target_flags = []
    adverse_values = []
    target_durations = []
    all_durations = []

    for distance, item in matches:
        weight = float(np.exp(-distance))

        weights.append(weight)

        target_flags.append(
            1 if item["outcome"] == "TARGET" else 0
        )

        adverse_values.append(item["max_adverse"])
        all_durations.append(item["duration"])

        if item["outcome"] == "TARGET":
            target_durations.append(
                (weight, item["duration"])
            )

    weights = np.array(weights)
    target_flags = np.array(target_flags)

    raw_rate = (
        np.sum(weights * target_flags)
        / np.sum(weights)
    ) * 100

    # Small samples are pulled toward the overall baseline.
    reliability = min(1.0, len(matches) / 40)

    adjusted_rate = (
        raw_rate * reliability
        + BASELINE_HIT_RATE * (1 - reliability)
    )

    average_adverse = float(
        np.average(adverse_values, weights=weights)
    )

    average_duration = float(
        np.average(all_durations, weights=weights)
    )

    if target_durations:
        target_weights = np.array(
            [x[0] for x in target_durations]
        )
        target_times = np.array(
            [x[1] for x in target_durations]
        )

        average_target_time = float(
            np.average(
                target_times,
                weights=target_weights
            )
        )
    else:
        average_target_time = None

    # Quality score: historical hit rate, adverse movement
    # and speed of successful target hits.
    adverse_penalty = max(
        0, average_adverse - 0.75
    ) * 8

    speed_penalty = 0

    if average_target_time is not None:
        speed_penalty = max(
            0, average_target_time - 180
        ) / 60 * 1.5

    quality_score = (
        adjusted_rate
        - adverse_penalty
        - speed_penalty
    )

    # Qualification requirements.
    if (
        len(matches) >= 30
        and adjusted_rate >= 35
        and average_adverse <= 1.0
    ):
        rating = "A"

    elif (
        len(matches) >= 20
        and adjusted_rate >= 28
        and average_adverse <= 1.5
    ):
        rating = "B"

    else:
        rating = "C"

    return {
        "match_rate": round(adjusted_rate, 1),
        "raw_match_rate": round(raw_rate, 1),
        "match_count": len(matches),
        "quality_score": round(quality_score, 2),
        "average_adverse": round(average_adverse, 2),
        "average_duration": round(average_duration),
        "average_target_time": (
            round(average_target_time)
            if average_target_time is not None
            else None
        ),
        "rating": rating
    }


# =====================================
# LIVE MARKET ANALYSIS
# =====================================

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
        setup = (
            "EARLY SHORT"
            if is_early_signal(row)
            else "DEVELOPING"
        )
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


# =====================================
# BACKTEST SUMMARY
# =====================================

def summarize_backtest(signals, stop_pct):
    outcomes = [
        test_trade(signal, stop_pct)
        for signal in signals
    ]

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


# =====================================
# USER INTERFACE
# =====================================

st.title("Top Hunter 2.6")
st.caption(
    "Historical copy-trade ranking | OKX USDT perpetual markets"
)

st.info(
    "A and B candidates pass historical quality requirements. "
    "Historical results are not guarantees of future performance. "
    "Fees, slippage and funding are not included."
)

market_count = st.slider(
    "Markets to scan",
    min_value=20,
    max_value=100,
    value=40,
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
        markets = get_markets()[:market_count]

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

        status.write("Calculating historical quality rankings...")

        history = build_historical_results(all_signals)

        for live in live_results:
            if live["Setup"] == "EARLY SHORT":
                match = historical_match(live, history)
            else:
                match = None

            if match:
                live["Rating"] = match["rating"]
                live["Historical Match %"] = match["match_rate"]
                live["Matched Trades"] = match["match_count"]
                live["Historical Quality"] = match["quality_score"]
                live["Matched Avg Adverse %"] = match["average_adverse"]
                live["Matched Avg Duration (min)"] = match["average_duration"]
                live["Avg Target Time (min)"] = match["average_target_time"]
            else:
                live["Rating"] = "UNRATED"
                live["Historical Match %"] = 0
                live["Matched Trades"] = 0
                live["Historical Quality"] = 0
                live["Matched Avg Adverse %"] = 0
                live["Matched Avg Duration (min)"] = 0
                live["Avg Target Time (min)"] = None

        st.session_state["live_results"] = live_results
        st.session_state["historical_signals"] = all_signals
        st.session_state["historical_results"] = history
        st.session_state["scan_errors"] = errors

        status.success("Scan completed successfully.")

    except Exception as error:
        st.error(f"Scanner error: {error}")


# =====================================
# DISPLAY RESULTS
# =====================================

if "live_results" in st.session_state:
    results = st.session_state["live_results"]
    signals = st.session_state["historical_signals"]

    df_results = pd.DataFrame(results)

    if not df_results.empty:
        early = df_results[
            df_results["Setup"] == "EARLY SHORT"
        ].copy()
    else:
        early = pd.DataFrame()

    if not early.empty:
        shortlist = early[
            early["Rating"].isin(["A", "B"])
        ].copy()

        shortlist = shortlist.sort_values(
            ["Historical Quality", "Historical Match %"],
            ascending=False
        )
    else:
        shortlist = pd.DataFrame()

    st.subheader("Live Market Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Markets Analyzed", len(df_results))
    col2.metric("Early Shorts", len(early))
    col3.metric("Qualified Candidates", len(shortlist))
    col4.metric("Historical Signals", len(signals))

    st.subheader("Copy Trading Priority List")

    if shortlist.empty:
        st.warning(
            "No candidates currently meet the A or B requirements."
        )
    else:
        columns = [
            "Pair",
            "Rating",
            "Historical Quality",
            "Historical Match %",
            "Matched Trades",
            "Matched Avg Adverse %",
            "Avg Target Time (min)",
            "Matched Avg Duration (min)",
            "RSI",
            "Volume Ratio",
            "Resistance Gap %",
            "15m Change %"
        ]

        st.dataframe(
            shortlist[columns],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Copy Trading Shortlist",
            shortlist[columns].to_csv(index=False),
            file_name="top_hunter_copy_shortlist.csv",
            mime="text/csv"
        )

    st.subheader("All Early Short Candidates")

    if not early.empty:
        st.dataframe(
            early.sort_values(
                "Historical Quality",
                ascending=False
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
        "Download All Market Results",
        df_results.to_csv(index=False),
        file_name="top_hunter_all_markets.csv",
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
        "Historical matching uses a 2% target and 1% stop. "
        "A/B ratings are screening categories, not probabilities "
        "or guarantees. Historical matches may overlap and are "
        "based on a limited candle history."
    )

    errors = st.session_state.get("scan_errors", [])

    if errors:
        with st.expander("API issues"):
            for error in errors:
                st.write(error)
