
import time
import requests
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# TOP HUNTER 3.1 — BTCC MULTI-TIMEFRAME SHORT HUNTER
# 5m entry trigger | 15m setup | 1h confirmation | 4h trend
# ============================================================

st.set_page_config(
    page_title="Top Hunter 3.1",
    page_icon="🎯",
    layout="wide"
)

BASE_URL = "https://openapi.okx.com"
REQUEST_TIMEOUT = 15

TARGET_PCT = 2.0
STOP_PCT = 1.0
MAX_HOLD_BARS = 96
TRAINING_SPLIT = 0.70
HISTORY_MATCHES = 50
BASELINE_HIT_RATE = 28.0

# Historical testing is intentionally limited to the
# highest-volume matched pairs to keep scans manageable.
HISTORICAL_MARKET_LIMIT = 20

# All pairs below came from the user's BTCC-to-OKX
# matched contract list. The base symbol is converted
# into the OKX USDT perpetual contract format.
BTCC_BASES = """
PEPE SHIB AKE WLFI FLOKI GALA DOGE BOME BIGTIME NOT OP
NIGHT TURBO TRUMP STRK PEOPLE IRYS SEI XRP ADA PIPPIN
WLD WIF ARB SAND FIL HBAR CFX SUI ACH PIEVERSE XLM PYTH
TRX CRV ONDO AEVO BRETT ALGO BREV NEAR JUP FET POL RAVE
TIA APT JTO CRO APE DOT GRT ASTER LUNA POPCAT LDO UNI
SNXX STX ETHFI SOXL SOL 1INCH RIVER KITE ZRO MANA ARKM
ICP THETA API3 LINK HYPE ATOM AVAX SNDK INJ KORU ETHW
ZEC PENDLE NVDA ORDI AXS ETC LTC SOXS SKHY GAS AR AAVE
ENS MSTR BCH SPCX OKB CL TRB MU INTC METIS BNB BZ DRAM
NBIS AAOI QQQ AXTI GOOGL MRVL RKLB SAMSUNG TSLA HOOD
EWY AMD AAPL COIN QNT SPY ORCL MSFT OPENAI AMZN TSM
NFLX META AVGO PLTR COST HYUNDAI ASML
""".split()

BTCC_CONTRACTS = [
    base + "-USDT-SWAP"
    for base in BTCC_BASES
]

session = requests.Session()
session.headers.update({"User-Agent": "TopHunter/3.1"})

st.title("🎯 Top Hunter 3.1")
st.caption(
    "BTCC Pair Scanner | 5m + 15m + 1h + 4h | "
    "Breakdown Hunter + Resistance Hunter"
)


# ============================================================
# OKX API
# ============================================================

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
def get_matched_markets():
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

    instrument_map = {
        item.get("instId"): item
        for item in instruments
    }

    markets = []
    unavailable = []

    for symbol in BTCC_CONTRACTS:
        instrument = instrument_map.get(symbol)
        ticker = ticker_map.get(symbol)

        if (
            not instrument
            or instrument.get("state") != "live"
            or not ticker
        ):
            unavailable.append(symbol)
            continue

        try:
            volume = float(ticker.get("volCcy24h", 0))
            price = float(ticker.get("last", 0))
        except (ValueError, TypeError):
            unavailable.append(symbol)
            continue

        if volume <= 0 or price <= 0:
            unavailable.append(symbol)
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

    return markets, unavailable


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


@st.cache_data(ttl=240)
def get_candles(symbol, bar, limit=300, history_pages=0):
    collected = []

    recent = get_json(
        "/api/v5/market/candles",
        {
            "instId": symbol,
            "bar": bar,
            "limit": str(limit)
        }
    )

    collected.extend(parse_candles(recent))

    if not collected:
        return pd.DataFrame()

    oldest = min(
        item["timestamp"] for item in collected
    )

    for _ in range(history_pages):
        try:
            older = get_json(
                "/api/v5/market/history-candles",
                {
                    "instId": symbol,
                    "bar": bar,
                    "limit": "300",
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

    return (
        df.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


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

    data["ema20"] = data["close"].ewm(
        span=20, adjust=False
    ).mean()

    data["ema50"] = data["close"].ewm(
        span=50, adjust=False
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

    data["change_pct"] = (
        data["close"].pct_change() * 100
    )

    data["previous_high"] = (
        data["high"].rolling(20).max().shift(1)
    )

    data["previous_low"] = (
        data["low"].rolling(20).min().shift(1)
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

    data["support_gap"] = (
        (data["close"] / data["previous_low"]) - 1
    ) * 100

    data["upper_wick"] = (
        data["high"] -
        data[["open", "close"]].max(axis=1)
    )

    data["body"] = (
        data["close"] - data["open"]
    ).abs()

    data["lower_wick"] = (
        data[["open", "close"]].min(axis=1) -
        data["low"]
    )

    return data.replace(
        [np.inf, -np.inf],
        np.nan
    )


# ============================================================
# MULTI-TIMEFRAME CONTEXT
# ============================================================

def get_timeframe_state(df):
    if df.empty or len(df) < 55:
        return None

    latest = add_indicators(df).iloc[-1]

    if pd.isna(latest["ema50"]):
        return None

    bearish = (
        latest["ema20"] < latest["ema50"]
        and latest["close"] < latest["ema20"]
    )

    weak = (
        latest["ema20"] < latest["ema50"]
        or latest["close"] < latest["ema20"]
    )

    return {
        "bearish": bool(bearish),
        "weak": bool(weak),
        "close": float(latest["close"]),
        "rsi": float(latest["rsi"]),
        "ema20": float(latest["ema20"]),
        "ema50": float(latest["ema50"])
    }


# ============================================================
# 15-MINUTE SETUP ENGINE
# ============================================================

def find_breakdown(row):
    required = [
        "previous_low", "ema9", "ema21",
        "rsi", "volume_ratio"
    ]

    if any(pd.isna(row.get(key)) for key in required):
        return False

    return bool(
        row["close"] < row["previous_low"]
        and row["ema9"] < row["ema21"]
        and row["rsi"] < 58
        and row["volume_ratio"] >= 1.10
    )


def find_resistance_rejection(row):
    required = [
        "previous_high", "resistance_gap",
        "rsi", "upper_wick", "body"
    ]

    if any(pd.isna(row.get(key)) for key in required):
        return False

    bearish_candle = (
        row["close"] < row["open"]
        and row["upper_wick"] >= max(
            row["body"] * 0.8,
            row["close"] * 0.0005
        )
    )

    return bool(
        0 <= row["resistance_gap"] <= 1.5
        and bearish_candle
        and 42 <= row["rsi"] <= 75
    )


def find_resistance_approach(row):
    required = [
        "previous_high", "resistance_gap", "rsi"
    ]

    if any(pd.isna(row.get(key)) for key in required):
        return False

    return bool(
        0 <= row["resistance_gap"] <= 1.5
        and 45 <= row["rsi"] <= 75
    )


# ============================================================
# 5-MINUTE ENTRY TRIGGER
# ============================================================

def five_minute_trigger(df, setup_type):
    if df.empty or len(df) < 25:
        return {
            "confirmed": False,
            "description": "5m data unavailable",
            "rsi": None,
            "volume_ratio": None
        }

    data = add_indicators(df)
    row = data.iloc[-1]

    if pd.isna(row["volume_ratio"]):
        volume_ratio = 0.0
    else:
        volume_ratio = float(row["volume_ratio"])

    rejection = (
        row["close"] < row["open"]
        and row["upper_wick"] >= max(
            row["body"] * 0.5,
            row["close"] * 0.0003
        )
    )

    bearish_momentum = (
        row["ema9"] < row["ema21"]
        and row["close"] < row["ema9"]
    )

    if setup_type == "RESISTANCE":
        confirmed = bool(
            rejection or bearish_momentum
        )
        description = (
            "5m rejection / bearish turn"
            if confirmed
            else "Waiting for 5m rejection"
        )
    else:
        confirmed = bool(
            bearish_momentum
            and volume_ratio >= 0.90
        )
        description = (
            "5m bearish momentum confirmed"
            if confirmed
            else "Waiting for 5m momentum"
        )

    return {
        "confirmed": confirmed,
        "description": description,
        "rsi": float(row["rsi"]),
        "volume_ratio": volume_ratio
    }


# ============================================================
# ENTRY ZONE CALCULATOR
# ============================================================

def calculate_short_setup(row, setup_type):
    current = float(row["close"])
    resistance = float(row["previous_high"])
    support = float(row["previous_low"])

    if current <= 0:
        return None

    if setup_type == "BREAKDOWN":
        entry = support * 1.001
        description = "Breakdown retest"

    elif setup_type == "RESISTANCE":
        entry = resistance * 0.998
        description = "Resistance rejection"

    else:
        return None

    distance = abs(entry / current - 1) * 100

    if distance > 3.0:
        return None

    stop = entry * (1 + STOP_PCT / 100)
    target = entry * (1 - TARGET_PCT / 100)

    if distance <= 0.25:
        status = "ENTRY ZONE"
    elif current < entry:
        status = "WAIT FOR RETEST"
    else:
        status = "ENTRY PASSED / REASSESS"

    return {
        "setup": setup_type,
        "description": description,
        "current": current,
        "entry": entry,
        "entry_low": entry * 0.9985,
        "entry_high": entry * 1.0015,
        "stop": stop,
        "target": target,
        "distance": distance,
        "status": status,
        "risk_reward": TARGET_PCT / STOP_PCT
    }


# ============================================================
# COMBINED FOUR-TIMEFRAME RANKING
# ============================================================

def confidence_score(row, state_1h, state_4h, trigger, setup_type):
    score = 0

    # Higher timeframes carry the greatest weight.
    if state_4h["bearish"]:
        score += 25
    elif state_4h["weak"]:
        score += 15

    if state_1h["bearish"]:
        score += 20
    elif state_1h["weak"]:
        score += 12

    # 15-minute setup confirmation.
    if row["ema9"] < row["ema21"]:
        score += 10

    if row["close"] < row["ema21"]:
        score += 10

    if setup_type == "BREAKDOWN":
        if row["close"] < row["previous_low"]:
            score += 10

    if setup_type == "RESISTANCE":
        if find_resistance_rejection(row):
            score += 10
        elif find_resistance_approach(row):
            score += 5

    # 5-minute entry timing.
    if trigger["confirmed"]:
        score += 15

    return min(score, 100)


# ============================================================
# ORIGINAL HISTORICAL BASELINE
# 15-MINUTE NEXT-CANDLE MARKET ENTRY
# ============================================================

def is_early_signal(row):
    required = [
        "ema9", "ema21", "rsi",
        "resistance_gap", "change_pct",
        "volume_ratio"
    ]

    if any(pd.isna(row.get(key)) for key in required):
        return False

    return bool(
        row["ema9"] < row["ema21"]
        and row["close"] < row["ema21"]
        and 38 <= row["rsi"] <= 62
        and 0.5 <= row["resistance_gap"] <= 4.0
        and -1.8 <= row["change_pct"] <= 0.5
    )


def test_trade(data, signal_index):
    entry_index = signal_index + 1

    if entry_index >= len(data):
        return None

    end_index = min(
        entry_index + MAX_HOLD_BARS,
        len(data)
    )

    if end_index - entry_index < MAX_HOLD_BARS:
        return None

    entry = float(data.iloc[entry_index]["open"])

    if entry <= 0:
        return None

    stop = entry * (1 + STOP_PCT / 100)
    target = entry * (1 - TARGET_PCT / 100)

    adverse_max = 0.0
    favourable_max = 0.0

    for index in range(entry_index, end_index):
        candle = data.iloc[index]
        high = float(candle["high"])
        low = float(candle["low"])

        adverse = (high / entry - 1) * 100
        favourable = (entry - low) / entry * 100

        adverse_max = max(adverse_max, adverse)
        favourable_max = max(favourable_max, favourable)

        # Conservative stop-first assumption.
        if high >= stop:
            return {
                "outcome": "STOP",
                "gross_return": -STOP_PCT,
                "adverse": adverse_max,
                "duration": (index - entry_index + 1) * 15,
                "target_time": None
            }

        if low <= target:
            minutes = (index - entry_index + 1) * 15
            return {
                "outcome": "TARGET",
                "gross_return": TARGET_PCT,
                "adverse": adverse_max,
                "duration": minutes,
                "target_time": minutes
            }

    exit_price = float(data.iloc[end_index - 1]["close"])
    gross = (entry - exit_price) / entry * 100

    return {
        "outcome": "TIMEOUT",
        "gross_return": gross,
        "adverse": adverse_max,
        "duration": MAX_HOLD_BARS * 15,
        "target_time": None
    }


def feature_record(row, symbol):
    return {
        "symbol": symbol,
        "rsi": float(row["rsi"]),
        "volume_ratio": float(row["volume_ratio"]),
        "resistance_gap": float(row["resistance_gap"]),
        "change_pct": float(row["change_pct"])
    }


def collect_segment_trades(data, symbol, start, end):
    trades = []

    start = max(25, start)
    end = min(end, len(data) - MAX_HOLD_BARS)

    next_allowed = start + 1

    for index in range(start, end):
        entry_index = index + 1

        if entry_index < next_allowed:
            continue

        row = data.iloc[index]

        if not is_early_signal(row):
            continue

        result = test_trade(data, index)

        if result is None:
            continue

        record = feature_record(row, symbol)
        record.update(result)
        trades.append(record)

        next_allowed = entry_index + MAX_HOLD_BARS

    return trades


# ============================================================
# HISTORICAL MATCHING
# ============================================================

def signal_distance(current, historical):
    rsi_distance = abs(
        current["rsi"] - historical["rsi"]
    ) / 12

    current_volume = max(current["volume_ratio"], 0.01)
    historical_volume = max(historical["volume_ratio"], 0.01)

    volume_distance = abs(
        np.log(current_volume / historical_volume)
    )

    resistance_distance = abs(
        current["resistance_gap"] -
        historical["resistance_gap"]
    ) / 1.5

    momentum_distance = abs(
        current["change_pct"] -
        historical["change_pct"]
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
        ranked.append((
            signal_distance(current, trade),
            trade
        ))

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

    targets = np.array([
        1.0 if item["outcome"] == "TARGET" else 0.0
        for item in matches
    ])

    raw_rate = float(
        np.average(targets, weights=weights) * 100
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

    target_items = [
        item for item in matches
        if item["outcome"] == "TARGET"
    ]

    if target_items:
        target_time = float(np.mean([
            item["target_time"] for item in target_items
        ]))
    else:
        target_time = None

    def speed_rate(minutes):
        weight = sum(
            weights[index]
            for index, item in enumerate(matches)
            if (
                item["outcome"] == "TARGET"
                and item["target_time"] is not None
                and item["target_time"] <= minutes
            )
        )
        return float(weight / total_weight * 100)

    within_6h = speed_rate(360)
    within_12h = speed_rate(720)
    within_24h = speed_rate(1440)

    if len(matches) >= 30 and adjusted_rate >= 35 and adverse <= 1.0:
        rating = "A"
    elif len(matches) >= 20 and adjusted_rate >= 28 and adverse <= 1.5:
        rating = "B"
    else:
        rating = "C"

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
        "adjusted_rate": adjusted_rate,
        "adverse": adverse,
        "target_time": target_time,
        "within_6h": within_6h,
        "within_12h": within_12h,
        "within_24h": within_24h,
        "suitability": suitability
    }


def summarize_trades(trades, cost_pct):
    if not trades:
        return None

    targets = [x for x in trades if x["outcome"] == "TARGET"]
    stops = [x for x in trades if x["outcome"] == "STOP"]
    timeouts = [x for x in trades if x["outcome"] == "TIMEOUT"]

    gross = [x["gross_return"] for x in trades]
    net = [x - cost_pct for x in gross]

    target_times = [
        x["target_time"] for x in targets
        if x["target_time"] is not None
    ]

    total = len(trades)

    return {
        "trades": total,
        "targets": len(targets),
        "stops": len(stops),
        "timeouts": len(timeouts),
        "target_rate": len(targets) / total * 100,
        "stop_rate": len(stops) / total * 100,
        "adverse": float(np.mean([x["adverse"] for x in trades])),
        "duration": float(np.mean([x["duration"] for x in trades])),
        "gross_average": float(np.mean(gross)),
        "net_average": float(np.mean(net)),
        "within_6h": sum(x <= 360 for x in target_times) / total * 100,
        "within_12h": sum(x <= 720 for x in target_times) / total * 100,
        "within_24h": sum(x <= 1440 for x in target_times) / total * 100
    }


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Top Hunter 3.1 settings")

historical_limit = st.sidebar.slider(
    "Pairs for historical analysis",
    10, 40, HISTORICAL_MARKET_LIMIT, 5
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
    "Estimated cost only. Actual BTCC fees, funding and "
    "execution costs may differ."
)

st.sidebar.write("**Timeframe roles**")
st.sidebar.write("4h: Major trend")
st.sidebar.write("1h: Trend confirmation")
st.sidebar.write("15m: Setup detection")
st.sidebar.write("5m: Entry timing")

st.sidebar.write("**Trade parameters**")
st.sidebar.write("Target: 2.0%")
st.sidebar.write("Stop: 1.0%")
st.sidebar.write("Maximum historical hold: 24 hours")

run_scan = st.button(
    "🚀 Run Top Hunter 3.1",
    type="primary",
    use_container_width=True
)


# ============================================================
# MAIN SCAN
# ============================================================

if run_scan:
    try:
        with st.spinner("Matching BTCC pairs to live OKX contracts..."):
            markets, unavailable = get_matched_markets()

        if not markets:
            st.error("No matched BTCC contracts are currently available.")
            st.stop()

        st.info(
            f"{len(markets)} matched contracts are available on OKX. "
            "Checking all four timeframes."
        )

        progress = st.progress(0)
        status = st.empty()

        setups = []
        scan_errors = []
        historical_data = {}
        market_history = []
        validation_trades = []
        training_trades = []
        usable_count = 0
        scanned_count = 0

        historical_symbols = {
            item["symbol"]
            for item in markets[:historical_limit]
        }

        for number, market in enumerate(markets):
            symbol = market["symbol"]

            status.write(
                f"Checking {symbol} ({number + 1}/{len(markets)})"
            )

            try:
                # Four timeframe data sets.
                raw_5m = get_candles(
                    symbol, "5m", limit=120
                )

                raw_15m = get_candles(
                    symbol, "15m", limit=300
                )

                raw_1h = get_candles(
                    symbol, "1H", limit=120
                )

                raw_4h = get_candles(
                    symbol, "4H", limit=120
                )

                if (
                    len(raw_5m) < 30
                    or len(raw_15m) < 60
                    or len(raw_1h) < 55
                    or len(raw_4h) < 55
                ):
                    scan_errors.append(
                        f"{symbol}: insufficient timeframe history"
                    )
                    continue

                data_15m = add_indicators(raw_15m)

                state_1h = get_timeframe_state(raw_1h)
                state_4h = get_timeframe_state(raw_4h)

                if state_1h is None or state_4h is None:
                    scan_errors.append(
                        f"{symbol}: timeframe indicators unavailable"
                    )
                    continue

                latest = data_15m.iloc[-1]

                required = [
                    "previous_high", "previous_low",
                    "resistance_gap", "rsi",
                    "ema9", "ema21"
                ]

                if any(pd.isna(latest.get(x)) for x in required):
                    continue

                scanned_count += 1
                usable_count += 1

                # Historical baseline: deeper 15m history
                # only for the selected highest-volume pairs.
                if symbol in historical_symbols:
                    historical_15m = get_candles(
                        symbol,
                        "15m",
                        limit=300,
                        history_pages=4
                    )

                    if len(historical_15m) >= 400:
                        historical_15m = add_indicators(
                            historical_15m
                        )

                        historical_data[symbol] = historical_15m

                        split = int(
                            len(historical_15m) * TRAINING_SPLIT
                        )

                        training_trades.extend(
                            collect_segment_trades(
                                historical_15m,
                                symbol,
                                25,
                                split
                            )
                        )

                        validation_trades.extend(
                            collect_segment_trades(
                                historical_15m,
                                symbol,
                                split,
                                len(historical_15m)
                            )
                        )

                # 5m trigger is evaluated against each 15m setup.
                setup_types = []

                if find_breakdown(latest):
                    setup_types.append("BREAKDOWN")

                if find_resistance_rejection(latest):
                    setup_types.append("RESISTANCE")
                elif find_resistance_approach(latest):
                    setup_types.append("RESISTANCE")

                for setup_type in setup_types:
                    setup = calculate_short_setup(
                        latest,
                        setup_type
                    )

                    if setup is None:
                        continue

                    trigger = five_minute_trigger(
                        raw_5m,
                        setup_type
                    )

                    confidence = confidence_score(
                        latest,
                        state_1h,
                        state_4h,
                        trigger,
                        setup_type
                    )

                    status_text = setup["status"]

                    if not trigger["confirmed"]:
                        status_text = "WAIT FOR 5m CONFIRMATION"
                    elif status_text == "ENTRY ZONE":
                        status_text = "ENTRY ZONE + 5m CONFIRMED"

                    setups.append({
                        "Pair": symbol,
                        "Setup": setup_type,
                        "Status": status_text,
                        "Confidence": confidence,
                        "Current Price": setup["current"],
                        "Entry Low": setup["entry_low"],
                        "Ideal Entry": setup["entry"],
                        "Entry High": setup["entry_high"],
                        "Stop": setup["stop"],
                        "Target": setup["target"],
                        "Distance to Entry %": setup["distance"],
                        "Risk/Reward": setup["risk_reward"],
                        "4h Trend": (
                            "BEARISH" if state_4h["bearish"]
                            else "WEAK" if state_4h["weak"]
                            else "BULLISH"
                        ),
                        "1h Trend": (
                            "BEARISH" if state_1h["bearish"]
                            else "WEAK" if state_1h["weak"]
                            else "BULLISH"
                        ),
                        "5m Trigger": trigger["description"],
                        "5m RSI": trigger["rsi"],
                        "5m Volume Ratio": trigger["volume_ratio"],
                        "15m RSI": float(latest["rsi"]),
                        "15m Volume Ratio": float(latest["volume_ratio"]),
                        "24h OKX Volume": market["volume"]
                    })

                # Keep the original 2.9 early-short comparison.
                if symbol in historical_data and is_early_signal(latest):
                    current = feature_record(latest, symbol)
                    match = historical_match(
                        current,
                        training_trades
                    )

                    if match:
                        current.update(match)
                        market_history.append(current)

            except Exception as error:
                scan_errors.append(
                    f"{symbol}: {str(error)[:120]}"
                )

            progress.progress(
                (number + 1) / len(markets)
            )

            # Small pause to be courteous to the public API.
            time.sleep(0.05)

        progress.progress(1.0)
        status.success("BTCC pair scan complete.")

        # ====================================================
        # PAIR COVERAGE
        # ====================================================

        st.subheader("BTCC pair coverage")

        columns = st.columns(4)

        columns[0].metric(
            "BTCC pairs supplied",
            len(BTCC_CONTRACTS)
        )

        columns[1].metric(
            "Live OKX matches",
            len(markets)
        )

        columns[2].metric(
            "Successfully scanned",
            scanned_count
        )

        columns[3].metric(
            "Unavailable / issues",
            len(unavailable) + len(scan_errors)
        )

        if unavailable:
            with st.expander(
                f"BTCC pairs without a live OKX match ({len(unavailable)})"
            ):
                st.write(", ".join(unavailable))

        if scan_errors:
            with st.expander(
                f"Pairs with scanning issues ({len(scan_errors)})"
            ):
                for issue in scan_errors:
                    st.write(issue)

        # ====================================================
        # SHORT-ENTRY OPPORTUNITIES
        # ====================================================

        st.subheader("🎯 Four-timeframe short opportunities")

        if setups:
            setup_df = pd.DataFrame(setups)

            setup_df = setup_df.sort_values(
                ["Confidence", "Distance to Entry %"],
                ascending=[False, True]
            )

            display_df = setup_df.copy()

            for column in [
                "Current Price", "Entry Low", "Ideal Entry",
                "Entry High", "Stop", "Target"
            ]:
                display_df[column] = display_df[column].map(
                    lambda value: f"{value:.8g}"
                )

            for column in [
                "Confidence", "Distance to Entry %",
                "5m RSI", "5m Volume Ratio",
                "15m RSI", "15m Volume Ratio"
            ]:
                display_df[column] = display_df[column].map(
                    lambda value: (
                        round(float(value), 2)
                        if pd.notna(value) else "N/A"
                    )
                )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download 3.1 short setups CSV",
                setup_df.to_csv(index=False),
                file_name="top_hunter_31_short_setups.csv",
                mime="text/csv"
            )

            columns = st.columns(3)

            columns[0].metric(
                "Breakdown setups",
                sum(x["Setup"] == "BREAKDOWN" for x in setups)
            )

            columns[1].metric(
                "Resistance setups",
                sum(x["Setup"] == "RESISTANCE" for x in setups)
            )

            columns[2].metric(
                "5m confirmed",
                sum(
                    "CONFIRMED" in x["Status"]
                    for x in setups
                )
            )

            st.subheader("Detailed entry levels")

            for item in setup_df.head(12).to_dict("records"):
                with st.expander(
                    f"{item['Pair']} — {item['Setup']} — "
                    f"{item['Status']}"
                ):
                    columns = st.columns(3)

                    columns[0].metric(
                        "Current price",
                        f"{item['Current Price']:.8g}"
                    )

                    columns[1].metric(
                        "Ideal short entry",
                        f"{item['Ideal Entry']:.8g}"
                    )

                    columns[2].metric(
                        "Confidence ranking",
                        f"{item['Confidence']}/100"
                    )

                    st.write(
                        f"**Entry zone:** "
                        f"{item['Entry Low']:.8g} – "
                        f"{item['Entry High']:.8g}"
                    )

                    st.write(
                        f"**Stop:** {item['Stop']:.8g}"
                    )

                    st.write(
                        f"**Target:** {item['Target']:.8g}"
                    )

                    st.write(
                        f"**4h trend:** {item['4h Trend']} | "
                        f"**1h trend:** {item['1h Trend']}"
                    )

                    st.write(
                        f"**5m trigger:** {item['5m Trigger']}"
                    )

                    st.write(
                        f"**Distance to entry:** "
                        f"{item['Distance to Entry %']:.2f}%"
                    )

        else:
            st.warning(
                "No qualifying breakdown or resistance setups "
                "were found in this scan."
            )

        # ====================================================
        # HISTORICAL CANDIDATE COMPARISON
        # ====================================================

        st.subheader("Historical early-short comparison")

        if market_history:
            market_history.sort(
                key=lambda x: x["suitability"],
                reverse=True
            )

            rows = []

            for item in market_history:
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
                    )
                })

            history_df = pd.DataFrame(rows)

            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download historical comparison CSV",
                history_df.to_csv(index=False),
                file_name="top_hunter_31_historical_candidates.csv",
                mime="text/csv"
            )

        else:
            st.info(
                "No current historical comparison candidates "
                "were available."
            )

        # ====================================================
        # INDEPENDENT VALIDATION
        # ====================================================

        st.subheader("Independent validation — original baseline")

        validation = summarize_trades(
            validation_trades,
            cost_pct
        )

        if validation:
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

            if validation["trades"] < 50:
                st.warning(
                    "Small validation sample. Results are preliminary."
                )
            else:
                st.info(
                    "This is the original 15m baseline validation. "
                    "It does not validate the new 5m entry trigger."
                )

        else:
            st.warning(
                "No complete independent validation trades were found."
            )

        # ====================================================
        # TRAINING SUMMARY
        # ====================================================

        st.subheader("Historical training summary")

        training = summarize_trades(
            training_trades,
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
        # IMPORTANT NOTES
        # ====================================================

        st.caption(
            "Top Hunter 3.1 scans mapped BTCC pairs using OKX "
            "USDT perpetual market data. 4h and 1h provide trend "
            "context, 15m identifies setups and 5m checks entry "
            "timing. Confidence is a ranking score, not a "
            "probability. Entry zones are estimates, not guaranteed "
            "fills or trade instructions. The historical baseline "
            "uses next-candle 15m market entries and does not "
            "validate the new four-timeframe entry method. Dedicated "
            "entry-price backtesting is still required. Historical "
            "simulation uses stop-first assumptions when stop and "
            "target are touched in the same candle. Estimated costs "
            "do not fully model funding, slippage, market impact or "
            "actual BTCC execution."
        )

    except Exception as error:
        st.error(f"Scanner error: {str(error)}")

else:
    st.info(
        "Press Run Top Hunter 3.1 to scan your matched BTCC pairs "
        "across all four timeframes."
    )

    st.markdown(
        """
        **Top Hunter 3.1 features**

        - Prioritizes mapped BTCC pairs
        - Checks live OKX contract availability
        - 4-hour major trend
        - 1-hour trend confirmation
        - 15-minute breakdown and resistance setups
        - 5-minute entry timing confirmation
        - Estimated entry zone, stop and target
        - Historical 15-minute baseline retained
        - CSV exports for opportunities and historical candidates
        """
    )
