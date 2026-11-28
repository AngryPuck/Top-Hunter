
import streamlit as st
import pandas as pd
import numpy as np
import requests
import time

BASE_URL = "https://openapi.okx.com"

TARGET_PCT = 2.0
STOP_LIMITS = [0.75, 1.0, 1.25, 1.5]
MAX_HOLD_BARS = 96

st.set_page_config(
    page_title="Top Hunter",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 TOP HUNTER")
st.caption("Version 2.3 — Copy Trading Optimizer")

st.info(
    "Copy-trading screening and historical testing only. "
    "No trades are executed. Historical performance does not "
    "guarantee future results."
)


# -------------------------
# OKX MARKET DATA
# -------------------------

def get_json(endpoint, params=None):
    response = requests.get(
        BASE_URL + endpoint,
        params=params,
        timeout=20,
        headers={"User-Agent": "TopHunter/2.3"}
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
        item["instId"]: item for item in tickers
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

        if symbol.split("-")[0] in ["BTC", "ETH"]:
            continue

        ticker = ticker_map.get(symbol)

        if not ticker:
            continue

        try:
            price = float(ticker.get("last", 0))
            volume = float(ticker.get("volCcy24h", 0))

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


def get_candles(symbol):
    candles = get_json(
        "/api/v5/market/candles",
        {
            "instId": symbol,
            "bar": "15m",
            "limit": "300"
        }
    )

    if len(candles) < 120:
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

    df["time"] = pd.to_numeric(
        df["time"],
        errors="coerce"
    )

    df = df[df["confirm"] == "1"].copy()

    df = df.dropna(
        subset=[
            "time", "open", "high",
            "low", "close", "volume"
        ]
    )

    df = df.sort_values("time").reset_index(drop=True)

    if len(df) < 120:
        return None

    return df


# -------------------------
# TECHNICAL INDICATORS
# -------------------------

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

    return (100 - 100 / (1 + rs)).fillna(50)


def prepare_indicators(df):
    df = df.copy()

    close = df["close"]

    df["ema9"] = close.ewm(
        span=9,
        adjust=False
    ).mean()

    df["ema21"] = close.ewm(
        span=21,
        adjust=False
    ).mean()

    df["rsi"] = calculate_rsi(close)

    df["change15"] = close.pct_change() * 100

    # Previous 20 completed candles, excluding current candle
    df["previous_high"] = (
        df["high"].shift(1).rolling(20).max()
    )

    df["previous_volume"] = (
        df["volume"].shift(1).rolling(20).mean()
    )

    df["volume_ratio"] = (
        df["volume"] / df["previous_volume"]
    )

    df["resistance_gap"] = (
        (df["previous_high"] - df["close"])
        / df["previous_high"]
    ) * 100

    df["ema_distance"] = (
        (df["close"] / df["ema9"]) - 1
    ) * 100

    return df


def is_early_signal(row):
    required = [
        "previous_high",
        "volume_ratio",
        "resistance_gap",
        "ema_distance",
        "change15",
        "rsi"
    ]

    if any(pd.isna(row[x]) for x in required):
        return False

    return (
        row["ema9"] < row["ema21"]
        and row["close"] < row["ema21"]
        and 38 <= row["rsi"] <= 62
        and 0.5 <= row["resistance_gap"] <= 4
        and abs(row["ema_distance"]) <= 1.5
        and -1.8 <= row["change15"] <= 0.5
    )


# -------------------------
# COPY TRADING RANKING
# -------------------------

def analyze_market(symbol, df):
    data = prepare_indicators(df)

    latest = data.iloc[-1]

    price = float(latest["close"])
    rsi = float(latest["rsi"])
    change = float(latest["change15"])
    volume_ratio = float(latest["volume_ratio"])
    resistance_gap = float(latest["resistance_gap"])
    ema_distance = float(latest["ema_distance"])

    original_score = 0

    if price < latest["ema9"]:
        original_score += 25

    if latest["ema9"] < latest["ema21"]:
        original_score += 25

    if 35 <= rsi <= 60:
        original_score += 20

    if change < 0:
        original_score += 15

    if volume_ratio >= 1.3:
        original_score += 15

    entry_score = 0

    if latest["ema9"] < latest["ema21"]:
        entry_score += 15

    if price < latest["ema21"]:
        entry_score += 15

    if 40 <= rsi <= 58:
        entry_score += 20
    elif 35 <= rsi <= 65:
        entry_score += 12

    if -1.2 <= change <= -0.1:
        entry_score += 15
    elif -2.0 <= change < 0:
        entry_score += 8

    if volume_ratio >= 1.5:
        entry_score += 15
    elif volume_ratio >= 1.2:
        entry_score += 10

    if abs(ema_distance) <= 0.8:
        entry_score += 20
    elif abs(ema_distance) <= 1.5:
        entry_score += 12

    # Resistance proximity bonus
    resistance_score = 0

    if 0.5 <= resistance_gap <= 1.5:
        resistance_score = 15
    elif 1.5 < resistance_gap <= 2.5:
        resistance_score = 10
    elif 2.5 < resistance_gap <= 4:
        resistance_score = 5

    copy_score = min(
        100,
        round(entry_score * 0.85 + resistance_score)
    )

    copy_safety_score = max(0, min(100, round(
        copy_score * 0.70 +
        (100 - abs(ema9_distance) * 20) * 0.15 +
        (100 - abs(rsi - 50) * 2) * 0.15
    )))

    warnings = []

    if rsi < 32:
        warnings.append("Oversold RSI")

    if change <= -2.5:
        warnings.append("Sharp 15m drop")

    if resistance_gap > 5:
        warnings.append("Far below recent resistance")

    if (
        price < latest["ema21"]
        and (price / latest["ema21"] - 1) * 100 <= -2.5
    ):
        warnings.append("Extended below EMA21")

    if warnings:
        setup = "LATE / EXTENDED"

    elif is_early_signal(latest):
        setup = "EARLY SHORT"

    elif (
        latest["ema9"] < latest["ema21"]
        and price < latest["ema21"]
    ):
        setup = "DEVELOPING"

    else:
        setup = "WATCH"

    if setup == "EARLY SHORT" and copy_score >= 75:
        rating = "A"

    elif setup == "EARLY SHORT" and copy_score >= 60:
        rating = "B"

    elif setup == "EARLY SHORT":
        rating = "C"

    else:
        rating = "-"

    return {
        "Pair": symbol,
        "Price": price,
        "Copy Score": copy_score,
        "Copy Safety"; copy_safety_score,
        "Rating": rating,
        "RSI": round(rsi, 1),
        "Volume Ratio": round(volume_ratio, 2),
        "15m Change %": round(change, 2),
        "Resistance Gap %": round(resistance_gap, 2),
        "EMA9 Distance %": round(ema_distance, 2),
        "Original Score": original_score,
        "Setup": setup,
        "Warning": ", ".join(warnings)
    }


# -------------------------
# HISTORICAL SIGNALS
# -------------------------

def find_historical_signals(df):
    data = prepare_indicators(df).reset_index(drop=True)

    signals = []

    # Reserve a complete 24-hour future window
    # after the next candle's opening entry.
    for i in range(25, len(data) - MAX_HOLD_BARS):

        if not is_early_signal(data.iloc[i]):
            continue

        entry_index = i + 1
        end_index = entry_index + MAX_HOLD_BARS - 1

        if end_index >= len(data):
            continue

        signals.append({
            "signal_index": i,
            "entry_index": entry_index,
            "end_index": end_index
        })

    return data, signals


def simulate_trade(data, signal, stop_pct):
    entry_index = signal["entry_index"]
    end_index = signal["end_index"]

    entry = float(data.iloc[entry_index]["open"])

    if entry <= 0:
        return None

    target_price = entry * (1 - TARGET_PCT / 100)
    stop_price = entry * (1 + stop_pct / 100)

    max_adverse = 0
    max_favourable = 0

    outcome = "TIMEOUT"
    exit_price = float(data.iloc[end_index]["close"])
    exit_index = end_index

    for j in range(entry_index, end_index + 1):

        candle = data.iloc[j]

        high = float(candle["high"])
        low = float(candle["low"])

        adverse = (high / entry - 1) * 100
        favourable = (1 - low / entry) * 100

        max_adverse = max(max_adverse, adverse)
        max_favourable = max(max_favourable, favourable)

        hit_stop = high >= stop_price
        hit_target = low <= target_price

        # Conservative assumption if both occur in one candle
        if hit_stop and hit_target:
            outcome = "STOP (same candle)"
            exit_price = stop_price
            exit_index = j
            break

        elif hit_stop:
            outcome = "STOP"
            exit_price = stop_price
            exit_index = j
            break

        elif hit_target:
            outcome = "TARGET"
            exit_price = target_price
            exit_index = j
            break

    gross_return = (1 - exit_price / entry) * 100

    duration = (exit_index - entry_index + 1) * 15

    signal_time = pd.to_datetime(
        int(data.iloc[signal["signal_index"]]["time"]),
        unit="ms",
        utc=True
    )

    return {
        "Signal Time (UTC)": signal_time,
        "Outcome": outcome,
        "Entry Price": entry,
        "Exit Price": exit_price,
        "Gross Return %": round(gross_return, 2),
        "Max Adverse %": round(max_adverse, 2),
        "Max Favourable %": round(max_favourable, 2),
        "Duration (minutes)": duration
    }


def backtest_market(symbol, df):
    data, signals = find_historical_signals(df)

    trades = []

    for signal in signals:
        for stop_pct in STOP_LIMITS:

            trade = simulate_trade(
                data,
                signal,
                stop_pct
            )

            if trade is not None:
                trade["Pair"] = symbol
                trade["Stop Limit %"] = stop_pct
                trades.append(trade)

    return trades


# -------------------------
# BACKTEST SUMMARY
# -------------------------

def summarize_backtest(trades_df):
    summaries = []

    for stop_pct in STOP_LIMITS:

        group = trades_df[
            trades_df["Stop Limit %"] == stop_pct
        ]

        if group.empty:
            continue

        total = len(group)

        targets = int(
            (group["Outcome"] == "TARGET").sum()
        )

        stops = int(
            group["Outcome"].str.startswith("STOP").sum()
        )

        timeouts = int(
            (group["Outcome"] == "TIMEOUT").sum()
        )

        resolved = targets + stops

        summaries.append({
            "Stop Limit %": stop_pct,
            "Signals Tested": total,
            "Targets": targets,
            "Stops": stops,
            "Timeouts": timeouts,
            "Target Rate %": round(targets / total * 100, 1),
            "Resolved Within 24h %": round(
                resolved / total * 100, 1
            ),
            "Average Adverse %": round(
                group["Max Adverse %"].mean(), 2
            ),
            "Average Favourable %": round(
                group["Max Favourable %"].mean(), 2
            ),
            "Average Duration (min)": round(
                group["Duration (minutes)"].mean(), 0
            ),
            "Average Gross Return %": round(
                group["Gross Return %"].mean(), 2
            )
        })

    return pd.DataFrame(summaries)


# -------------------------
# STREAMLIT INTERFACE
# -------------------------

st.subheader("Copy Trading Settings")

st.write(
    f"Profit target: {TARGET_PCT}% | "
    "Maximum holding time: 24 hours"
)

st.write(
    "Floating-loss limits being tested: "
    "0.75%, 1%, 1.25% and 1.5%"
)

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

        markets = get_market()[:scan_limit]

        live_results = []
        all_trades = []
        errors = 0

        total = len(markets)

        for i, market in enumerate(markets):

            symbol = market["symbol"]

            status.write(
                f"Scanning {symbol} ({i + 1}/{total})"
            )

            try:
                candles = get_candles(symbol)

                if candles is not None:

                    live_results.append(
                        analyze_market(symbol, candles)
                    )

                    all_trades.extend(
                        backtest_market(symbol, candles)
                    )

            except Exception:
                errors += 1

            progress.progress(
                int((i + 1) / total * 100)
            )

            time.sleep(0.08)

        if not live_results:
            st.warning(
                "No market results returned. Please try again."
            )

        else:

            results = pd.DataFrame(live_results)

            results = results.sort_values(
                ["Copy Score", "Original Score"],
                ascending=False
            ).reset_index(drop=True)

            early = results[
                results["Setup"] == "EARLY SHORT"
            ]

            developing = results[
                results["Setup"] == "DEVELOPING"
            ]

            late = results[
                results["Setup"] == "LATE / EXTENDED"
            ]

            st.success("Top Hunter scan completed!")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Scanned", len(results))
            c2.metric("Early Shorts", len(early))
            c3.metric("Developing", len(developing))
            c4.metric("Late / Extended", len(late))

            if errors:
                st.caption(
                    f"{errors} markets could not be analyzed."
                )

            st.header("🏹 Copy Trading Candidates")

            if len(early):
                st.dataframe(
                    early,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No early short candidates found.")

            st.subheader("Developing Bearish Setups")

            if len(developing):
                st.dataframe(
                    developing,
                    use_container_width=True,
                    hide_index=True
                )

            st.subheader("Late / Extended — Avoid Chasing")

            if len(late):
                st.dataframe(
                    late,
                    use_container_width=True,
                    hide_index=True
                )

            st.subheader("All Current Market Results")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.header("📊 Copy Trading Backtest")

            if all_trades:

                trades_df = pd.DataFrame(all_trades)

                summary = summarize_backtest(trades_df)

                st.write(
                    "All four stop limits are tested against the "
                    "same historical signal set. Each signal is "
                    "evaluated independently."
                )

                st.subheader("Compare Floating-Loss Limits")

                st.dataframe(
                    summary,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("Historical Test Details")

                selected_stop = st.selectbox(
                    "View trades using this stop limit",
                    STOP_LIMITS,
                    index=1,
                    format_func=lambda x: f"{x}% stop"
                )

                selected_trades = trades_df[
                    trades_df["Stop Limit %"] == selected_stop
                ].copy()

                st.dataframe(
                    selected_trades.sort_values(
                        "Signal Time (UTC)",
                        ascending=False
                    ),
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download Backtest Results",
                    data=trades_df.to_csv(index=False),
                    file_name="top_hunter_23_backtest.csv",
                    mime="text/csv"
                )

                st.download_button(
                    "Download Stop Comparison",
                    data=summary.to_csv(index=False),
                    file_name="top_hunter_23_comparison.csv",
                    mime="text/csv"
                )

                st.caption(
                    "Only signals with a complete 24-hour future "
                    "window are included. Entries use the next "
                    "15-minute candle open. If target and stop are "
                    "both touched in one candle, the stop is counted "
                    "first. Results are gross and exclude fees, "
                    "slippage and funding. Historical signals can "
                    "overlap and are evaluated independently."
                )

            else:
                st.warning(
                    "No complete historical signals were found "
                    "in the available candle history."
                )

            st.caption(
                "OKX provides up to 300 recent candles in this scan, "
                "so the historical sample is limited."
            )

    except Exception as e:
        st.error(f"Scanner error: {e}")


st.divider()

st.caption(
    "Top Hunter 2.3 | OKX public data | "
    "USDT perpetuals | Copy Trading Mode"
)
