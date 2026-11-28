
import time
import requests
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# TOP HUNTER 2.7 — BACKTEST RELIABILITY
# ============================================================

st.set_page_config(
    page_title="Top Hunter 2.7",
    page_icon="🎯",
    layout="wide"
)

BASE_URL = "https://openapi.okx.com"
BAR = "15m"

RECENT_CANDLES = 300
HISTORY_PAGES = 4
MAX_CANDLES = RECENT_CANDLES * (HISTORY_PAGES + 1)

MAX_HOLD_BARS = 96
TARGET_PCT = 2.0
STOP_PCT = 1.0
STOP_LIMITS = [0.75, 1.0, 1.25, 1.5]

HISTORY_MATCHES = 50
BASELINE_HIT_RATE = 28.0
TRAINING_SPLIT = 0.70

REQUEST_TIMEOUT = 15

st.title("🎯 Top Hunter 2.7")
st.caption(
    "OKX USDT perpetual scanner | Early short entries | "
    "Historical quality ranking and independent validation"
)

# ============================================================
# API HELPERS
# ============================================================

session = requests.Session()
session.headers.update({"User-Agent": "TopHunter/2.7"})


def get_json(path, params=None):
    url = BASE_URL + path

    response = session.get(
        url,
        params=params,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()
    result = response.json()

    if result.get("code") != "0":
        raise ValueError(
            result.get("msg", "Unknown OKX API error")
        )

    return result.get("data", [])


# ============================================================
# MARKET LIST
# ============================================================

@st.cache_data(ttl=180)
def get_markets():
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

        if not symbol.endswith("-USDT-SWAP"):
            continue

        if instrument.get("state") != "live":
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
        except (ValueError, TypeError):
            continue

        if volume <= 0 or price <= 0:
            continue

        markets.append({
            "symbol": symbol,
            "volume": volume,
            "price": price
        })

    markets.sort(
        key=lambda item: item["volume"],
        reverse=True
    )

    return markets


# ============================================================
# CANDLE DOWNLOAD
# ============================================================

def parse_candles(rows):
    parsed = []

    for row in rows:
        try:
            if len(row) < 9:
                continue

            # Only use completed candles.
            if str(row[8]) != "1":
                continue

            parsed.append({
                "timestamp": int(row[0]),
                "open": float(row[1]),
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "volume": float(row[5])
            })

        except (ValueError, TypeError, IndexError):
            continue

    return parsed


@st.cache_data(ttl=300)
def get_candles(symbol):
    collected = []

    # First retrieve the most recent 300 candles.
    recent = get_json(
        "/api/v5/market/candles",
        {
            "instId": symbol,
            "bar": BAR,
            "limit": str(RECENT_CANDLES)
        }
    )

    collected.extend(parse_candles(recent))

    if not collected:
        return pd.DataFrame()

    # Retrieve older candles in additional pages.
    oldest_timestamp = min(
        item["timestamp"] for item in collected
    )

    for page in range(HISTORY_PAGES):
        try:
            older = get_json(
                "/api/v5/market/history-candles",
                {
                    "instId": symbol,
                    "bar": BAR,
                    "limit": str(RECENT_CANDLES),
                    "after": str(oldest_timestamp)
                }
            )

            parsed = parse_candles(older)

            if not parsed:
                break

            new_items = [
                item for item in parsed
                if item["timestamp"] < oldest_timestamp
            ]

            if not new_items:
                break

            collected.extend(new_items)

            new_oldest = min(
                item["timestamp"] for item in new_items
            )

            if new_oldest >= oldest_timestamp:
                break

            oldest_timestamp = new_oldest

            # Keep requests comfortably spaced.
            time.sleep(0.10)

        except Exception:
            break

    df = pd.DataFrame(collected)

    if df.empty:
        return df

    df = (
        df.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    return df.tail(MAX_CANDLES).reset_index(drop=True)


# ============================================================
# INDICATORS
# ============================================================

def add_indicators(df):
    data = df.copy()

    data["ema9"] = data["close"].ewm(
        span=9,
        adjust=False
    ).mean()

    data["ema21"] = data["close"].ewm(
        span=21,
        adjust=False
    ).mean()

    delta = data["close"].diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / 14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["rsi"] = 100 - (100 / (1 + rs))
    data["rsi"] = data["rsi"].fillna(50)

    data["change_15m"] = (
        data["close"].pct_change() * 100
    )

    data["previous_high"] = (
        data["high"].rolling(20).max().shift(1)
    )

    data["previous_volume"] = (
        data["volume"].rolling(20).mean().shift(1)
    )

    data["volume_ratio"] = (
        data["volume"] /
        data["previous_volume"].replace(0, np.nan)
    )

    data["resistance_gap"] = (
        (data["previous_high"] / data["close"]) - 1
    ) * 100

    data["ema9_distance"] = (
        (data["close"] / data["ema9"]) - 1
    ) * 100

    return data.replace(
        [np.inf, -np.inf],
        np.nan
    )


# ============================================================
# EARLY SHORT SIGNAL
# ============================================================

def is_early_signal(row):
    required = [
        "ema9",
        "ema21",
        "rsi",
        "resistance_gap",
        "ema9_distance",
        "change_15m",
        "volume_ratio"
    ]

    if any(pd.isna(row.get(key)) for key in required):
        return False

    return bool(
        row["ema9"] < row["ema21"]
        and row["close"] < row["ema21"]
        and 38 <= row["rsi"] <= 62
        and 0.5 <= row["resistance_gap"] <= 4.0
        and abs(row["ema9_distance"]) <= 1.5
        and -1.8 <= row["change_15m"] <= 0.5
    )


def get_entry_score(row):
    score = 0

    if row["ema9"] < row["ema21"]:
        score += 25

    if row["close"] < row["ema21"]:
        score += 20

    if 42 <= row["rsi"] <= 56:
        score += 20
    elif 38 <= row["rsi"] <= 62:
        score += 12

    if 0.5 <= row["resistance_gap"] <= 2.5:
        score += 15
    elif 2.5 < row["resistance_gap"] <= 4:
        score += 8

    if abs(row["ema9_distance"]) <= 0.75:
        score += 10
    elif abs(row["ema9_distance"]) <= 1.5:
        score += 5

    if -1.0 <= row["change_15m"] <= 0:
        score += 10

    return score


# ============================================================
# TRADE SIMULATION
# ============================================================

def test_trade(data, signal_index, stop_pct=STOP_PCT):
    entry_index = signal_index + 1

    if entry_index >= len(data):
        return None

    end_index = min(
        entry_index + MAX_HOLD_BARS,
        len(data)
    )

    # A complete 24-hour test is required.
    if end_index - entry_index < MAX_HOLD_BARS:
        return None

    entry_price = float(
        data.iloc[entry_index]["open"]
    )

    if entry_price <= 0:
        return None

    stop_price = entry_price * (1 + stop_pct / 100)
    target_price = entry_price * (1 - TARGET_PCT / 100)

    max_adverse = 0.0
    max_favourable = 0.0

    for index in range(entry_index, end_index):
        candle = data.iloc[index]

        high = float(candle["high"])
        low = float(candle["low"])

        adverse = (
            (high / entry_price) - 1
        ) * 100

        favourable = (
            (entry_price - low) / entry_price
        ) * 100

        max_adverse = max(max_adverse, adverse)
        max_favourable = max(max_favourable, favourable)

        # Conservative assumption:
        # If stop and target are both touched in one candle,
        # count the stop first.
        if high >= stop_price:
            return {
                "outcome": "STOP",
                "adverse": max_adverse,
                "favourable": max_favourable,
                "duration": (index - entry_index + 1) * 15,
                "target_time": None
            }

        if low <= target_price:
            return {
                "outcome": "TARGET",
                "adverse": max_adverse,
                "favourable": max_favourable,
                "duration": (index - entry_index + 1) * 15,
                "target_time": (index - entry_index + 1) * 15
            }

    last_close = float(
        data.iloc[end_index - 1]["close"]
    )

    return {
        "outcome": "TIMEOUT",
        "adverse": max_adverse,
        "favourable": max_favourable,
        "duration": MAX_HOLD_BARS * 15,
        "target_time": None,
        "exit_price": last_close
    }


# ============================================================
# HISTORICAL SIGNAL COLLECTION
# ============================================================

def feature_record(row, symbol):
    return {
        "symbol": symbol,
        "rsi": float(row["rsi"]),
        "volume_ratio": float(row["volume_ratio"]),
        "resistance_gap": float(row["resistance_gap"]),
        "change_15m": float(row["change_15m"])
    }


def collect_segment_trades(data, symbol, start_index, end_index):
    """
    Collect signals whose complete 24-hour trade windows
    fit inside the requested chronological segment.

    Trades on the same pair cannot overlap.
    """

    trades = []
    next_allowed_entry = start_index + 1

    start = max(25, start_index)
    end = min(end_index, len(data) - MAX_HOLD_BARS)

    for index in range(start, end):
        entry_index = index + 1

        if entry_index < next_allowed_entry:
            continue

        row = data.iloc[index]

        if not is_early_signal(row):
            continue

        result = test_trade(
            data,
            index,
            STOP_PCT
        )

        if result is None:
            continue

        record = feature_record(row, symbol)
        record.update(result)

        trades.append(record)

        # The next trade must begin after this trade's
        # maximum 24-hour test window.
        next_allowed_entry = (
            entry_index + MAX_HOLD_BARS
        )

    return trades


# ============================================================
# HISTORICAL MATCHING
# ============================================================

def signal_distance(current, historical):
    rsi_distance = abs(
        current["rsi"] - historical["rsi"]
    ) / 12

    current_volume = max(
        current["volume_ratio"], 0.01
    )

    historical_volume = max(
        historical["volume_ratio"], 0.01
    )

    volume_distance = abs(
        np.log(current_volume / historical_volume)
    )

    resistance_distance = abs(
        current["resistance_gap"] -
        historical["resistance_gap"]
    ) / 1.5

    momentum_distance = abs(
        current["change_15m"] -
        historical["change_15m"]
    ) / 1.0

    return (
        0.25 * rsi_distance
        + 0.25 * volume_distance
        + 0.30 * resistance_distance
        + 0.20 * momentum_distance
    )


def historical_match(current, training_history):
    if not training_history:
        return None

    ranked = []

    for trade in training_history:
        distance = signal_distance(current, trade)

        ranked.append((distance, trade))

    ranked.sort(key=lambda item: item[0])

    matches = [
        item[1]
        for item in ranked[:HISTORY_MATCHES]
    ]

    if not matches:
        return None

    distances = np.array(
        [item[0] for item in ranked[:len(matches)]],
        dtype=float
    )

    weights = np.exp(-distances)
    weight_total = weights.sum()

    if weight_total <= 0:
        return None

    target_values = np.array([
        1.0 if item["outcome"] == "TARGET" else 0.0
        for item in matches
    ])

    raw_rate = float(
        np.average(target_values, weights=weights) * 100
    )

    reliability = min(1.0, len(matches) / 40)

    adjusted_rate = (
        raw_rate * reliability
        + BASELINE_HIT_RATE * (1 - reliability)
    )

    adverse = float(np.average(
        [item["adverse"] for item in matches],
        weights=weights
    ))

    duration = float(np.average(
        [item["duration"] for item in matches],
        weights=weights
    ))

    target_matches = [
        item for item in matches
        if item["outcome"] == "TARGET"
    ]

    if target_matches:
        target_weights = np.array([
            weights[index]
            for index, item in enumerate(matches)
            if item["outcome"] == "TARGET"
        ])

        target_time = float(np.average(
            [item["target_time"] for item in target_matches],
            weights=target_weights
        ))
    else:
        target_time = None

    quality = (
        adjusted_rate
        - max(0, adverse - 0.75) * 8
    )

    if target_time is not None:
        quality -= (
            max(0, target_time - 180) / 60
        ) * 1.5

    if (
        len(matches) >= 30
        and adjusted_rate >= 35
        and adverse <= 1.0
    ):
        rating = "A"

    elif (
        len(matches) >= 20
        and adjusted_rate >= 28
        and adverse <= 1.5
    ):
        rating = "B"

    else:
        rating = "C"

    return {
        "rating": rating,
        "matches": len(matches),
        "raw_rate": raw_rate,
        "adjusted_rate": adjusted_rate,
        "adverse": adverse,
        "duration": duration,
        "target_time": target_time,
        "quality": quality
    }


# ============================================================
# VALIDATION SUMMARY
# ============================================================

def summarize_trades(trades):
    if not trades:
        return {
            "trades": 0,
            "targets": 0,
            "stops": 0,
            "timeouts": 0,
            "target_rate": None,
            "stop_rate": None,
            "adverse": None,
            "favourable": None,
            "duration": None,
            "target_time": None
        }

    targets = [
        item for item in trades
        if item["outcome"] == "TARGET"
    ]

    stops = [
        item for item in trades
        if item["outcome"] == "STOP"
    ]

    timeouts = [
        item for item in trades
        if item["outcome"] == "TIMEOUT"
    ]

    target_times = [
        item["target_time"]
        for item in targets
        if item["target_time"] is not None
    ]

    total = len(trades)

    return {
        "trades": total,
        "targets": len(targets),
        "stops": len(stops),
        "timeouts": len(timeouts),
        "target_rate": len(targets) / total * 100,
        "stop_rate": len(stops) / total * 100,
        "adverse": np.mean([
            item["adverse"] for item in trades
        ]),
        "favourable": np.mean([
            item["favourable"] for item in trades
        ]),
        "duration": np.mean([
            item["duration"] for item in trades
        ]),
        "target_time": (
            np.mean(target_times)
            if target_times else None
        )
    }


# ============================================================
# USER CONTROLS
# ============================================================

st.sidebar.header("Scanner settings")

market_limit = st.sidebar.slider(
    "Markets to scan",
    min_value=20,
    max_value=100,
    value=40,
    step=10
)

st.sidebar.write("**Strategy settings**")
st.sidebar.write("Timeframe: 15 minutes")
st.sidebar.write("Target: 2.0%")
st.sidebar.write("Copy-trading stop: 1.0%")
st.sidebar.write("Maximum holding time: 24 hours")
st.sidebar.write("History target: up to 1,500 candles")

run_scan = st.button(
    "🚀 Run Top Hunter 2.7",
    type="primary",
    use_container_width=True
)


# ============================================================
# MAIN SCAN
# ============================================================

if run_scan:

    try:
        with st.spinner("Loading OKX USDT perpetual markets..."):
            markets = get_markets()

        if not markets:
            st.error("No eligible OKX USDT markets returned.")
            st.stop()

        selected_markets = markets[:market_limit]

        st.info(
            f"Scanning {len(selected_markets)} markets. "
            "Historical data retrieval may take a little time."
        )

        progress = st.progress(0)
        status = st.empty()

        live_candidates = []
        training_history = []
        validation_trades = []

        total_bars = []

        errors = []

        for market_number, market in enumerate(selected_markets):
            symbol = market["symbol"]

            status.write(
                f"Scanning {symbol} "
                f"({market_number + 1}/{len(selected_markets)})"
            )

            try:
                raw_data = get_candles(symbol)

                if len(raw_data) < 250:
                    errors.append(
                        f"{symbol}: only {len(raw_data)} candles"
                    )
                    continue

                data = add_indicators(raw_data)

                if len(data) < 250:
                    continue

                total_bars.append(len(data))

                split_index = int(
                    len(data) * TRAINING_SPLIT
                )

                # Earlier 70%: training only.
                training_trades = collect_segment_trades(
                    data,
                    symbol,
                    25,
                    split_index
                )

                training_history.extend(training_trades)

                # Later 30%: independent validation.
                heldout_trades = collect_segment_trades(
                    data,
                    symbol,
                    split_index,
                    len(data)
                )

                validation_trades.extend(heldout_trades)

                # Current live signal.
                latest = data.iloc[-1]

                if is_early_signal(latest):
                    candidate = feature_record(
                        latest,
                        symbol
                    )

                    candidate.update({
                        "price": float(latest["close"]),
                        "entry_score": get_entry_score(latest),
                        "volume_24h": market["volume"]
                    })

                    match = historical_match(
                        candidate,
                        training_history
                    )

                    # Matching is repeated after all markets
                    # have been scanned, so this first result
                    # is deliberately not used.
                    live_candidates.append(candidate)

            except Exception as error:
                errors.append(
                    f"{symbol}: {str(error)[:120]}"
                )

            progress.progress(
                (market_number + 1) / len(selected_markets)
            )

        # Recalculate every candidate against the complete
        # training history from the entire scan.
        final_candidates = []

        for candidate in live_candidates:
            match = historical_match(
                candidate,
                training_history
            )

            if match is None:
                continue

            candidate.update(match)

            if match["rating"] in ["A", "B"]:
                final_candidates.append(candidate)

        final_candidates.sort(
            key=lambda item: item["quality"],
            reverse=True
        )

        progress.progress(1.0)
        status.success("Scan complete.")

        # ====================================================
        # HISTORY QUALITY
        # ====================================================

        st.subheader("Historical data quality")

        if total_bars:
            st.write(
                f"Markets with usable data: {len(total_bars)}"
            )

            st.write(
                f"Average candles per market: "
                f"{np.mean(total_bars):.0f}"
            )

            st.write(
                f"Training trades: {len(training_history)}"
            )

            st.write(
                f"Independent validation trades: "
                f"{len(validation_trades)}"
            )

            st.write(
                f"Training/validation split: "
                f"{TRAINING_SPLIT:.0%} / "
                f"{1 - TRAINING_SPLIT:.0%}"
            )

        # ====================================================
        # LIVE CANDIDATES
        # ====================================================

        st.subheader("Qualified copy-trading candidates")

        if final_candidates:
            display_rows = []

            for item in final_candidates:
                target_time = item["target_time"]

                display_rows.append({
                    "Pair": item["symbol"],
                    "Rating": item["rating"],
                    "Price": item["price"],
                    "Entry Score": item["entry_score"],
                    "Adjusted Target Rate %": round(
                        item["adjusted_rate"], 1
                    ),
                    "Matched Trades": item["matches"],
                    "Avg Adverse %": round(
                        item["adverse"], 2
                    ),
                    "Avg Target Time (min)": (
                        round(target_time)
                        if target_time is not None
                        else "N/A"
                    ),
                    "Avg Duration (min)": round(
                        item["duration"]
                    ),
                    "Quality Score": round(
                        item["quality"], 2
                    )
                })

            candidate_df = pd.DataFrame(display_rows)

            st.dataframe(
                candidate_df,
                use_container_width=True,
                hide_index=True
            )

            csv = candidate_df.to_csv(index=False)

            st.download_button(
                "Download qualified candidates CSV",
                csv,
                file_name="top_hunter_27_candidates.csv",
                mime="text/csv"
            )

            a_count = sum(
                item["rating"] == "A"
                for item in final_candidates
            )

            b_count = sum(
                item["rating"] == "B"
                for item in final_candidates
            )

            st.success(
                f"{len(final_candidates)} qualified candidates: "
                f"{a_count} A-rated and {b_count} B-rated."
            )

        else:
            st.warning(
                "No candidates currently meet the A/B requirements. "
                "This does not necessarily mean there are no short setups."
            )

        # ====================================================
        # HELD-OUT VALIDATION
        # ====================================================

        st.subheader("Independent validation — 1% stop / 2% target")

        validation = summarize_trades(validation_trades)

        if validation["trades"] > 0:
            columns = st.columns(4)

            columns[0].metric(
                "Validation trades",
                validation["trades"]
            )

            columns[1].metric(
                "Target rate",
                f"{validation['target_rate']:.1f}%"
            )

            columns[2].metric(
                "Stop rate",
                f"{validation['stop_rate']:.1f}%"
            )

            columns[3].metric(
                "Timeouts",
                validation["timeouts"]
            )

            columns = st.columns(4)

            columns[0].metric(
                "Average adverse",
                f"{validation['adverse']:.2f}%"
            )

            columns[1].metric(
                "Average favourable",
                f"{validation['favourable']:.2f}%"
            )

            columns[2].metric(
                "Average duration",
                f"{validation['duration']:.0f} min"
            )

            columns[3].metric(
                "Average target time",
                (
                    f"{validation['target_time']:.0f} min"
                    if validation["target_time"] is not None
                    else "N/A"
                )
            )

            if validation["trades"] < 50:
                st.warning(
                    "The validation sample is still small. "
                    "Treat these results as preliminary."
                )

            elif validation["trades"] < 100:
                st.info(
                    "The validation sample is useful but still "
                    "needs more trades before strong conclusions."
                )

            else:
                st.info(
                    "A larger independent validation sample is available. "
                    "Continue monitoring it as more history accumulates."
                )

        else:
            st.warning(
                "No complete non-overlapping validation trades were found. "
                "More history or more scanned markets may be needed."
            )

        # ====================================================
        # TRAINING BACKTEST BY STOP
        # ====================================================

        st.subheader("Training backtest — stop comparison")

        stop_rows = []

        for stop in STOP_LIMITS:
            stop_trades = []

            # Re-test the same non-overlapping training signal
            # locations at each stop size.
            for historical in training_history:
                # The stored outcomes are based on 1% stop.
                # This section reports the 1% benchmark only.
                if stop == STOP_PCT:
                    stop_trades.append(historical)

            if stop == STOP_PCT:
                summary = summarize_trades(stop_trades)

                stop_rows.append({
                    "Stop %": stop,
                    "Trades": summary["trades"],
                    "Targets": summary["targets"],
                    "Stops": summary["stops"],
                    "Timeouts": summary["timeouts"],
                    "Target Rate %": (
                        round(summary["target_rate"], 1)
                        if summary["target_rate"] is not None
                        else None
                    ),
                    "Avg Adverse %": (
                        round(summary["adverse"], 2)
                        if summary["adverse"] is not None
                        else None
                    )
                })

        if stop_rows:
            st.dataframe(
                pd.DataFrame(stop_rows),
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "The historical adjusted target rate is a similarity-weighted "
            "historical result, not a guaranteed probability. "
            "Validation trades are separate from training trades. "
            "The backtest assumes stop-first execution when both stop "
            "and target are touched in the same candle. Fees, slippage "
            "and funding are not included."
        )

        # ====================================================
        # ERRORS
        # ====================================================

        if errors:
            with st.expander(
                f"Markets with data or scanning issues ({len(errors)})"
            ):
                for error in errors:
                    st.write(error)

    except Exception as error:
        st.error(f"Scanner error: {str(error)}")


else:
    st.info(
        "Select the number of markets in the sidebar, "
        "then press Run Top Hunter 2.7."
    )

    st.markdown(
        """
        **Version 2.7 improvements**

        - Up to 1,500 completed 15-minute candles per market
        - Separate chronological training and validation periods
        - Non-overlapping historical trades on each pair
        - Candidate ratings based only on training history
        - Independent validation results
        - All qualifying A and B candidates displayed
        """
    )
