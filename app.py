
import time
import requests
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# TOP HUNTER 2.9 — COPY TRADING SPEED OPTIMIZER
# ============================================================

st.set_page_config(
    page_title="Top Hunter 2.9",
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
HISTORY_MATCHES = 50
BASELINE_HIT_RATE = 28.0
TRAINING_SPLIT = 0.70

WATCHLIST = [
    "MEW-USDT-SWAP",
    "BLUR-USDT-SWAP",
    "MOVE-USDT-SWAP",
    "FLOKI-USDT-SWAP",
    "RLS-USDT-SWAP",
    "GALA-USDT-SWAP"
]

REQUEST_TIMEOUT = 15

st.title("🎯 Top Hunter 2.9")
st.caption(
    "Copy Trading Speed Optimizer | OKX USDT perpetuals | "
    "15-minute early short detection"
)

# ============================================================
# API
# ============================================================

session = requests.Session()
session.headers.update({"User-Agent": "TopHunter/2.9"})


def get_json(path, params=None):
    response = session.get(
        BASE_URL + path,
        params=params,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()
    result = response.json()

    if result.get("code") != "0":
        raise ValueError(result.get("msg", "OKX API error"))

    return result.get("data", [])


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
        item["instId"]: item for item in tickers
    }

    markets = []

    for instrument in instruments:
        symbol = instrument.get("instId", "")

        if not symbol.endswith("-USDT-SWAP"):
            continue

        if instrument.get("state") != "live":
            continue

        if symbol.split("-")[0] in ["BTC", "ETH"]:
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
# HISTORICAL CANDLES
# ============================================================

def parse_candles(rows):
    parsed = []

    for row in rows:
        try:
            if len(row) < 9 or str(row[8]) != "1":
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

    oldest = min(
        item["timestamp"] for item in collected
    )

    for _ in range(HISTORY_PAGES):
        try:
            older = get_json(
                "/api/v5/market/history-candles",
                {
                    "instId": symbol,
                    "bar": BAR,
                    "limit": str(RECENT_CANDLES),
                    "after": str(oldest)
                }
            )

            parsed = parse_candles(older)

            new_items = [
                item for item in parsed
                if item["timestamp"] < oldest
            ]

            if not new_items:
                break

            collected.extend(new_items)

            new_oldest = min(
                item["timestamp"] for item in new_items
            )

            if new_oldest >= oldest:
                break

            oldest = new_oldest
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
        span=9, adjust=False
    ).mean()

    data["ema21"] = data["close"].ewm(
        span=21, adjust=False
    ).mean()

    delta = data["close"].diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / 14, adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / 14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["rsi"] = (
        100 - (100 / (1 + rs))
    ).fillna(50)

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
        "ema9", "ema21", "rsi",
        "resistance_gap", "ema9_distance",
        "change_15m", "volume_ratio"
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
    elif row["resistance_gap"] <= 4:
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

        # Conservative: stop first if both levels are touched.
        if high >= stop_price:
            return {
                "outcome": "STOP",
                "gross_return": -stop_pct,
                "adverse": max_adverse,
                "favourable": max_favourable,
                "duration": (index - entry_index + 1) * 15,
                "target_time": None
            }

        if low <= target_price:
            return {
                "outcome": "TARGET",
                "gross_return": TARGET_PCT,
                "adverse": max_adverse,
                "favourable": max_favourable,
                "duration": (index - entry_index + 1) * 15,
                "target_time": (index - entry_index + 1) * 15
            }

    exit_price = float(
        data.iloc[end_index - 1]["close"]
    )

    gross_return = (
        (entry_price - exit_price) / entry_price
    ) * 100

    return {
        "outcome": "TIMEOUT",
        "gross_return": gross_return,
        "adverse": max_adverse,
        "favourable": max_favourable,
        "duration": MAX_HOLD_BARS * 15,
        "target_time": None
    }


# ============================================================
# NON-OVERLAPPING TRAINING AND VALIDATION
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
    trades = []

    start = max(25, start_index)
    end = min(
        end_index,
        len(data) - MAX_HOLD_BARS
    )

    next_allowed_entry = start + 1

    for index in range(start, end):
        entry_index = index + 1

        if entry_index < next_allowed_entry:
            continue

        row = data.iloc[index]

        if not is_early_signal(row):
            continue

        result = test_trade(data, index, STOP_PCT)

        if result is None:
            continue

        record = feature_record(row, symbol)
        record.update(result)

        trades.append(record)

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
    )

    return (
        0.25 * rsi_distance
        + 0.25 * volume_distance
        + 0.30 * resistance_distance
        + 0.20 * momentum_distance
    )


def historical_match(current, history):
    if not history:
        return None

    ranked = []

    for trade in history:
        distance = signal_distance(current, trade)
        ranked.append((distance, trade))

    ranked.sort(key=lambda item: item[0])

    selected = ranked[:HISTORY_MATCHES]

    matches = [item[1] for item in selected]

    if not matches:
        return None

    weights = np.exp(
        -np.array([item[0] for item in selected])
    )

    total_weight = float(weights.sum())

    if total_weight <= 0:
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

    target_indices = [
        index for index, item in enumerate(matches)
        if item["outcome"] == "TARGET"
    ]

    if target_indices:
        target_time = float(np.average(
            [matches[index]["target_time"] for index in target_indices],
            weights=weights[target_indices]
        ))
    else:
        target_time = None

    # Candidate-specific target speed.
    # Denominator is the weight of ALL 50 matches.
    # Numerator includes only target wins inside each window.

    def weighted_speed_rate(max_minutes):
        qualifying_weight = sum(
            weights[index]
            for index, item in enumerate(matches)
            if (
                item["outcome"] == "TARGET"
                and item["target_time"] is not None
                and item["target_time"] <= max_minutes
            )
        )

        return float(
            qualifying_weight / total_weight * 100
        )

    within_6h = weighted_speed_rate(360)
    within_12h = weighted_speed_rate(720)
    within_24h = weighted_speed_rate(1440)

    quality = (
        adjusted_rate
        - max(0, adverse - 0.75) * 8
    )

    if target_time is not None:
        quality -= max(0, target_time - 180) / 60 * 1.5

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

    # Copy-trading suitability score.
    # Ranking score only — NOT a probability.
    safety = max(0, 1 - adverse / 2.0)

    suitability = (
        0.40 * adjusted_rate
        + 20 * safety
        + 0.20 * within_6h
        + 0.10 * within_12h
        + 0.10 * within_24h
    )

    return {
        "rating": rating,
        "matches": len(matches),
        "raw_rate": raw_rate,
        "adjusted_rate": adjusted_rate,
        "adverse": adverse,
        "duration": duration,
        "target_time": target_time,
        "within_6h": within_6h,
        "within_12h": within_12h,
        "within_24h": within_24h,
        "quality": quality,
        "suitability": suitability
    }


# ============================================================
# PERFORMANCE SUMMARIES
# ============================================================

def summarize_trades(trades, cost_pct):
    if not trades:
        return None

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

    gross_returns = [
        item["gross_return"] for item in trades
    ]

    net_returns = [
        value - cost_pct for value in gross_returns
    ]

    total = len(trades)

    return {
        "trades": total,
        "targets": len(targets),
        "stops": len(stops),
        "timeouts": len(timeouts),
        "target_rate": len(targets) / total * 100,
        "stop_rate": len(stops) / total * 100,
        "adverse": float(np.mean([
            item["adverse"] for item in trades
        ])),
        "duration": float(np.mean([
            item["duration"] for item in trades
        ])),
        "target_time": (
            float(np.mean(target_times))
            if target_times else None
        ),
        "gross_average": float(np.mean(gross_returns)),
        "net_average": float(np.mean(net_returns)),
        "within_6h": (
            sum(value <= 360 for value in target_times)
            / total * 100
        ),
        "within_12h": (
            sum(value <= 720 for value in target_times)
            / total * 100
        ),
        "within_24h": (
            sum(value <= 1440 for value in target_times)
            / total * 100
        )
    }


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Scanner settings")

market_limit = st.sidebar.slider(
    "Markets to scan",
    20, 100, 40, 10
)

cost_pct = st.sidebar.number_input(
    "Estimated round-trip cost (%)",
    min_value=0.0,
    max_value=1.0,
    value=0.10,
    step=0.01,
    format="%.2f"
)

st.sidebar.caption(
    "Cost is an estimate applied to each completed trade. "
    "Replace it with your actual BTCC fees and execution costs."
)

st.sidebar.write("**Strategy**")
st.sidebar.write("Timeframe: 15 minutes")
st.sidebar.write("Target: 2.0%")
st.sidebar.write("Stop: 1.0%")
st.sidebar.write("Maximum hold: 24 hours")

run_scan = st.button(
    "🚀 Run Top Hunter 2.9",
    type="primary",
    use_container_width=True
)


# ============================================================
# MAIN SCAN
# ============================================================

if run_scan:

    try:
        with st.spinner("Loading OKX markets..."):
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

        live_candidates = {}
        training_history = []
        validation_trades = []
        market_data = {}
        total_bars = []
        errors = []

        for number, market in enumerate(selected_markets):
            symbol = market["symbol"]

            status.write(
                f"Scanning {symbol} ({number + 1}/{len(selected_markets)})"
            )

            try:
                raw = get_candles(symbol)

                if len(raw) < 250:
                    errors.append(
                        f"{symbol}: only {len(raw)} candles"
                    )
                    continue

                data = add_indicators(raw)

                if len(data) < 250:
                    continue

                market_data[symbol] = data
                total_bars.append(len(data))

                split = int(
                    len(data) * TRAINING_SPLIT
                )

                training_history.extend(
                    collect_segment_trades(
                        data, symbol, 25, split
                    )
                )

                validation_trades.extend(
                    collect_segment_trades(
                        data, symbol, split, len(data)
                    )
                )

                latest = data.iloc[-1]

                if is_early_signal(latest):
                    live_candidates[symbol] = {
                        **feature_record(latest, symbol),
                        "price": float(latest["close"]),
                        "entry_score": get_entry_score(latest),
                        "volume_24h": market["volume"]
                    }

            except Exception as error:
                errors.append(
                    f"{symbol}: {str(error)[:120]}"
                )

            progress.progress(
                (number + 1) / len(selected_markets)
            )

        # Include watchlist coins even if outside the
        # highest-volume market selection.
        watchlist_data = {}

        for symbol in WATCHLIST:
            if symbol in market_data:
                watchlist_data[symbol] = market_data[symbol]
                continue

            if symbol in live_candidates:
                continue

            try:
                raw = get_candles(symbol)

                if len(raw) < 250:
                    continue

                data = add_indicators(raw)
                watchlist_data[symbol] = data

                split = int(
                    len(data) * TRAINING_SPLIT
                )

                training_history.extend(
                    collect_segment_trades(
                        data, symbol, 25, split
                    )
                )

                validation_trades.extend(
                    collect_segment_trades(
                        data, symbol, split, len(data)
                    )
                )

                latest = data.iloc[-1]

                if is_early_signal(latest):
                    live_candidates[symbol] = {
                        **feature_record(latest, symbol),
                        "price": float(latest["close"]),
                        "entry_score": get_entry_score(latest),
                        "volume_24h": 0
                    }

            except Exception as error:
                errors.append(
                    f"Watchlist {symbol}: {str(error)[:100]}"
                )

        # Score all current signals against the complete
        # training history.
        final_candidates = []

        for symbol, candidate in live_candidates.items():
            match = historical_match(
                candidate,
                training_history
            )

            if match is None:
                continue

            candidate.update(match)
            final_candidates.append(candidate)

        final_candidates.sort(
            key=lambda item: item["suitability"],
            reverse=True
        )

        progress.progress(1.0)
        status.success("Scan complete.")

        # ====================================================
        # DATA QUALITY
        # ====================================================

        st.subheader("Historical data quality")

        columns = st.columns(4)

        columns[0].metric(
            "Markets with data",
            len(total_bars)
        )

        columns[1].metric(
            "Average candles",
            f"{np.mean(total_bars):.0f}" if total_bars else "N/A"
        )

        columns[2].metric(
            "Training trades",
            len(training_history)
        )

        columns[3].metric(
            "Validation trades",
            len(validation_trades)
        )

        # ====================================================
        # COPY TRADING CANDIDATES
        # ====================================================

        st.subheader("Copy-trading candidates")

        if final_candidates:
            rows = []

            for item in final_candidates:
                rows.append({
                    "Pair": item["symbol"],
                    "Rating": item["rating"],
                    "Suitability": round(item["suitability"], 1),
                    "Adjusted Target %": round(item["adjusted_rate"], 1),
                    "6h Target %": round(item["within_6h"], 1),
                    "12h Target %": round(item["within_12h"], 1),
                    "24h Target %": round(item["within_24h"], 1),
                    "Matches": item["matches"],
                    "Avg Adverse %": round(item["adverse"], 2),
                    "Target Time (min)": (
                        round(item["target_time"])
                        if item["target_time"] is not None
                        else "N/A"
                    ),
                    "Entry Score": item["entry_score"]
                })

            candidate_df = pd.DataFrame(rows)

            st.dataframe(
                candidate_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download candidates CSV",
                candidate_df.to_csv(index=False),
                file_name="top_hunter_29_candidates.csv",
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
                f"{len(final_candidates)} current signals: "
                f"{a_count} A, {b_count} B, "
                f"{len(final_candidates) - a_count - b_count} C."
            )

        else:
            st.warning(
                "No current early-short signals found."
            )

        # ====================================================
        # WATCHLIST
        # ====================================================

        st.subheader("Your six-coin watchlist")

        watch_rows = []

        for symbol in WATCHLIST:
            if symbol in live_candidates:
                item = live_candidates[symbol]

                watch_rows.append({
                    "Pair": symbol,
                    "Current Signal": "Early short",
                    "Rating": item.get("rating", "Pending"),
                    "Suitability": (
                        round(item["suitability"], 1)
                        if "suitability" in item else "Pending"
                    ),
                    "Adjusted Target %": (
                        round(item["adjusted_rate"], 1)
                        if "adjusted_rate" in item else "Pending"
                    ),
                    "6h Target %": (
                        round(item["within_6h"], 1)
                        if "within_6h" in item else "Pending"
                    ),
                    "12h Target %": (
                        round(item["within_12h"], 1)
                        if "within_12h" in item else "Pending"
                    ),
                    "24h Target %": (
                        round(item["within_24h"], 1)
                        if "within_24h" in item else "Pending"
                    ),
                    "Avg Adverse %": (
                        round(item["adverse"], 2)
                        if "adverse" in item else "Pending"
                    )
                })

            elif symbol in watchlist_data or symbol in market_data:
                watch_rows.append({
                    "Pair": symbol,
                    "Current Signal": "No early short",
                    "Rating": "—",
                    "Suitability": "—",
                    "Adjusted Target %": "—",
                    "6h Target %": "—",
                    "12h Target %": "—",
                    "24h Target %": "—",
                    "Avg Adverse %": "—"
                })

            else:
                watch_rows.append({
                    "Pair": symbol,
                    "Current Signal": "Data unavailable",
                    "Rating": "—",
                    "Suitability": "—",
                    "Adjusted Target %": "—",
                    "6h Target %": "—",
                    "12h Target %": "—",
                    "24h Target %": "—",
                    "Avg Adverse %": "—"
                })

        st.dataframe(
            pd.DataFrame(watch_rows),
            use_container_width=True,
            hide_index=True
        )

        # ====================================================
        # INDEPENDENT VALIDATION
        # ====================================================

        st.subheader("Independent validation")

        validation = summarize_trades(
            validation_trades,
            cost_pct
        )

        if validation:
            columns = st.columns(4)

            columns[0].metric(
                "Trades",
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
                "Average duration",
                f"{validation['duration']:.0f} min"
            )

            columns[2].metric(
                "Gross average return",
                f"{validation['gross_average']:+.3f}%"
            )

            columns[3].metric(
                "Estimated net average",
                f"{validation['net_average']:+.3f}%"
            )

            st.write("**Target speed — percentage of all validation trades**")

            speed_df = pd.DataFrame([
                {
                    "Target window": "Within 6 hours",
                    "Percentage": round(
                        validation["within_6h"], 1
                    )
                },
                {
                    "Target window": "Within 12 hours",
                    "Percentage": round(
                        validation["within_12h"], 1
                    )
                },
                {
                    "Target window": "Within 24 hours",
                    "Percentage": round(
                        validation["within_24h"], 1
                    )
                }
            ])

            st.dataframe(
                speed_df,
                use_container_width=True,
                hide_index=True
            )

            if validation["trades"] < 50:
                st.warning(
                    "Small validation sample. Results are preliminary."
                )
            elif validation["trades"] < 100:
                st.info(
                    "Validation sample is useful but needs more trades."
                )
            else:
                st.info(
                    "A meaningful independent validation sample is available. "
                    "Continue monitoring it as more data accumulates."
                )

        else:
            st.warning(
                "No complete independent validation trades were found."
            )

        # ====================================================
        # TRAINING SUMMARY
        # ====================================================

        st.subheader("Training results")

        training = summarize_trades(
            training_history,
            cost_pct
        )

        if training:
            columns = st.columns(4)

            columns[0].metric(
                "Training trades",
                training["trades"]
            )

            columns[1].metric(
                "Target rate",
                f"{training['target_rate']:.1f}%"
            )

            columns[2].metric(
                "Average adverse",
                f"{training['adverse']:.2f}%"
            )

            columns[3].metric(
                "Estimated net average",
                f"{training['net_average']:+.3f}%"
            )

        # ====================================================
        # NOTES AND ERRORS
        # ====================================================

        st.caption(
            "Suitability is a ranking score, not a probability. "
            "Candidate-specific speed rates use the 50 closest "
            "similar training trades, weighted by similarity. "
            "The denominator includes all selected matches, not "
            "only winning trades. Independent validation remains "
            "separate from candidate matching. All historical trades "
            "use a conservative stop-first assumption when stop and "
            "target are touched in one candle. Estimated costs are "
            "deducted once per completed trade. Funding, market impact "
            "and actual execution differences are not included."
        )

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
        "Choose your market count and estimated round-trip cost, "
        "then press Run Top Hunter 2.9."
    )

    st.markdown(
        """
        **Version 2.9 improvements**

        - Candidate-specific 6, 12 and 24-hour target rates
        - Speed-weighted copy-trading suitability ranking
        - Six-coin watchlist with individual speed figures
        - 6, 12 and 24-hour independent validation retained
        - Estimated net return after trading costs
        - Independent validation retained
        - All current A/B/C candidates displayed
        """
    )
