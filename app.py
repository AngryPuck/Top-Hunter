
import streamlit as st
import pandas as pd
import numpy as np
import requests
import time

BASE_URL = "https://openapi.okx.com"

TARGET_PCT = 2.0
STOP_PCT = 1.5
MAX_HOLD_BARS = 96

st.set_page_config(
    page_title="Top Hunter",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 TOP HUNTER")
st.caption("Version 2.2 — Early Entry + Historical Backtesting")

st.info(
    "Experimental screening tool. Historical results do not guarantee "
    "future performance. No trades are executed."
)


def get_json(endpoint, params=None):
    response = requests.get(
        BASE_URL + endpoint,
        params=params,
        timeout=20,
        headers={"User-Agent": "TopHunter/2.2"}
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

    df["time"] = pd.to_numeric(
        df["time"],
        errors="coerce"
    )

    df = df[df["confirm"] == "1"].copy()

    df = df.dropna(
        subset=["time", "open", "high", "low", "close", "volume"]
    )

    df = df.sort_values("time").reset_index(drop=True)

    if len(df) < 40:
        return None

    return df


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

    df["previous_high"] = (
        df["high"].shift(1).rolling(20).max()
    )

    df["previous_volume"] = (
        df["volume"].shift(1).rolling(20).mean()
    )

    df["volume_ratio"] = (
        df["volume"] / df["previous_volume"]
    )

    df["drop_from_high"] = (
        (df["close"] / df["previous_high"]) - 1
    ) * 100

    df["ema_distance"] = (
        (df["close"] / df["ema9"]) - 1
    ) * 100

    return df


def is_early_signal(row):
    if pd.isna(row["previous_high"]):
        return False

    if pd.isna(row["volume_ratio"]):
        return False

    return (
        row["ema9"] < row["ema21"]
        and row["close"] < row["ema21"]
        and 38 <= row["rsi"] <= 62
        and -4 <= row["drop_from_high"] <= -0.5
        and abs(row["ema_distance"]) <= 1.5
        and -1.8 <= row["change15"] <= 0.5
    )


def analyze_market(symbol, df):
    data = prepare_indicators(df)

    latest = data.iloc[-1]
    previous = data.iloc[-2]

    price = float(latest["close"])
    rsi = float(latest["rsi"])
    change = float(latest["change15"])
    volume_ratio = float(latest["volume_ratio"])
    drop_from_high = float(latest["drop_from_high"])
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

    warnings = []

    if rsi < 32:
        warnings.append("Oversold RSI")

    if change <= -2.5:
        warnings.append("Sharp 15m drop")

    if drop_from_high <= -5:
        warnings.append("Far below recent high")

    if (
        price < latest["ema21"]
        and (price / latest["ema21"] - 1) * 100 <= -2.5
    ):
        warnings.append("Extended below EMA21")

    if warnings:
        setup = "LATE / EXTENDED"

    elif is_early_signal(latest):
        setup = "EARLY SHORT"

    elif latest["ema9"] < latest["ema21"] and price < latest["ema21"]:
        setup = "DEVELOPING"

    else:
        setup = "WATCH"

    return {
        "Pair": symbol,
        "Price": price,
        "RSI": round(rsi, 1),
        "Volume Ratio": round(volume_ratio, 2),
        "15m Change %": round(change, 2),
        "Original Score": original_score,
        "Entry Score": entry_score,
        "Setup": setup,
        "From Recent High %": round(drop_from_high, 2),
        "EMA9 Distance %": round(ema_distance, 2),
        "Warning": ", ".join(warnings)
    }


def backtest_market(symbol, df):
    data = prepare_indicators(df).reset_index(drop=True)

    trades = []
    i = 25

    while i < len(data) - 1:

        signal = data.iloc[i]

        if not is_early_signal(signal):
            i += 1
            continue

        entry_index = i + 1
        entry = float(data.iloc[entry_index]["open"])

        if entry <= 0:
            i += 1
            continue

        target_price = entry * (1 - TARGET_PCT / 100)
        stop_price = entry * (1 + STOP_PCT / 100)

        end_index = min(
            entry_index + MAX_HOLD_BARS,
            len(data) - 1
        )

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

        profit_pct = (1 - exit_price / entry) * 100

        start_time = pd.to_datetime(
            int(data.iloc[entry_index]["time"]),
            unit="ms",
            utc=True
        )

        end_time = pd.to_datetime(
            int(data.iloc[exit_index]["time"]),
            unit="ms",
            utc=True
        )

        duration = max(
            15,
            (exit_index - entry_index + 1) * 15
        )

        trades.append({
            "Pair": symbol,
            "Signal Time (UTC)": start_time,
            "Outcome": outcome,
            "Entry Price": entry,
            "Exit Price": exit_price,
            "Gross Return %": round(profit_pct, 2),
            "Max Adverse %": round(max_adverse, 2),
            "Max Favourable %": round(max_favourable, 2),
            "Duration (minutes)": duration
        })

        # Do not overlap hypothetical trades on the same pair.
        i = exit_index + 1

    return trades


# Main interface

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

        markets = get_market()[:scan_limit]

        live_results = []
        all_trades = []
        errors = 0

        total = len(markets)

        for i, market in enumerate(markets):

            symbol = market["symbol"]

            status.write(
                f"Scanning and backtesting {symbol} "
                f"({i + 1}/{total})"
            )

            try:
                candles = get_candles(symbol)

                if candles is not None:

                    live_result = analyze_market(
                        symbol,
                        candles
                    )

                    live_results.append(live_result)

                    historical_trades = backtest_market(
                        symbol,
                        candles
                    )

                    all_trades.extend(historical_trades)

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
                ["Entry Score", "Original Score"],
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

            st.success("Scan and backtest completed!")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Scanned", len(results))
            c2.metric("Early Shorts", len(early))
            c3.metric("Developing", len(developing))
            c4.metric("Late / Extended", len(late))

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
                st.info("No early short setups found.")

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

            st.subheader("All Current Market Results")

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

            st.divider()

            st.header("📊 Historical Backtesting")

            st.write(
                f"Target: {TARGET_PCT}% | "
                f"Stop: {STOP_PCT}% | "
                f"Maximum holding: 24 hours"
            )

            if all_trades:

                trades_df = pd.DataFrame(all_trades)

                total_trades = len(trades_df)

                targets = int(
                    (trades_df["Outcome"] == "TARGET").sum()
                )

                stops = int(
                    trades_df["Outcome"].str.startswith("STOP").sum()
                )

                timeouts = int(
                    (trades_df["Outcome"] == "TIMEOUT").sum()
                )

                target_rate = targets / total_trades * 100

                stop_rate = stops / total_trades * 100

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Historical Signals", total_trades)
                c2.metric("Target Reached", f"{targets} ({target_rate:.1f}%)")
                c3.metric("Stopped Out", f"{stops} ({stop_rate:.1f}%)")
                c4.metric("Timed Out", timeouts)

                st.subheader("Movement Against and In Favour")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Average Max Adverse",
                    f"{trades_df['Max Adverse %'].mean():.2f}%"
                )

                c2.metric(
                    "Average Max Favourable",
                    f"{trades_df['Max Favourable %'].mean():.2f}%"
                )

                c3.metric(
                    "Average Holding Time",
                    f"{trades_df['Duration (minutes)'].mean():.0f} min"
                )

                st.subheader("Historical Trade Details")

                st.dataframe(
                    trades_df.sort_values(
                        "Signal Time (UTC)",
                        ascending=False
                    ),
                    use_container_width=True,
                    hide_index=True
                )

                csv = trades_df.to_csv(index=False)

                st.download_button(
                    "Download Backtest Trades",
                    data=csv,
                    file_name="top_hunter_backtest.csv",
                    mime="text/csv"
                )

                st.caption(
                    "Signals are generated from completed historical "
                    "candles. Entries use the following candle's open. "
                    "Trades on each pair do not overlap. Same-candle "
                    "target and stop hits count as a stop. Results are "
                    "gross and exclude fees, slippage and funding."
                )

            else:
                st.warning(
                    "No historical early-short signals were found "
                    "in the available candle history. Try scanning "
                    "more markets."
                )

            st.caption(
                "Historical sample: up to 300 completed 15-minute "
                "candles per pair, approximately 75 hours."
            )

    except Exception as e:
        st.error(f"Scanner error: {e}")


st.divider()

st.caption(
    "Top Hunter 2.2 | OKX public data | USDT perpetuals | "
    "Screening and historical testing only"
)
