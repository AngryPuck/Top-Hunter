
import time
import requests
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# TOP HUNTER 3.1 — BTCC MATCH OPTIMIZER
# ============================================================

st.set_page_config(
    page_title="Top Hunter 3.1",
    page_icon="🎯",
    layout="wide"
)

BASE_URL = "https://openapi.okx.com"

RECENT_CANDLES = 300
HISTORY_PAGES = 4
MAX_CANDLES = RECENT_CANDLES * (HISTORY_PAGES + 1)

MAX_HOLD_BARS = 96
TARGET_PCT = 2.0
STOP_PCT = 1.0
HISTORY_MATCHES = 50
BASELINE_HIT_RATE = 28.0
TRAINING_SPLIT = 0.70
REQUEST_TIMEOUT = 15

# ============================================================
# BTCC CONTRACT LIST
# Exact BTCUSDT and ETHUSDT are excluded.
# Related contracts such as BTCMINIUSDT remain eligible.
# ============================================================

BTCC_RAW = """
1000BONKUSDT
1INCHUSDT
AAOIUSDT
AAPLUSDT
AAVEUSDT
ACHUSDT
ADAUSDT
AEVOUSDT
AKEUSDT
ALGOUSDT
AMDUSDT
AMZNUSDT
ANTUSDT
APEUSDT
API3USDT
APTUSDT
ARUSDT
ARBUSDT
ARKMUSDT
ASMLUSDT
ASTERUSDT
ATOMUSDT
AVAXUSDT
AVGOUSDT
AXSUSDT
AXTIUSDT
BCHUSDT
BIGTIMEUSDT
BLESSUSDT
BNBUSDT
BOMEUSDT
BRETTUSDT
BREVUSDT
BSVUSDT
BTCUSDT
BTCMINIUSDT
BZUSDT
CFXUSDT
CLUSDT
COINUSDT
COSTUSDT
CROUSDT
CRVUSDT
DOGEUSDT
DOTUSDT
DRAMUSDT
ENSUSDT
ETCUSDT
ETHUSDT
ETHFIUSDT
ETHWUSDT
EVAAUSDT
EWYUSDT
FETUSDT
FILUSDT
FLOKIUSDT
FLRUSDT
GALAUSDT
GASUSDT
GOLDUSDT
GOOGLUSDT
GRTUSDT
HBARUSDT
HOODUSDT
HYPEUSDT
HYUNDAIUSDT
ICPUSDT
IDUSDT
INJUSDT
INTCUSDT
IRYSUSDT
JASMYUSDT
JTOUSDT
JUPUSDT
KASUSDT
KITEUSDT
KORUUSDT
LDOUSDT
LINKUSDT
LTCUSDT
LUNAUSDT
LUNCUSDT
M-BABYDOGEUSDT
MANAUSDT
MANTAUSDT
METAUSDT
METISUSDT
MNTUSDT
MRVLUSDT
MSFTUSDT
MSTRUSDT
MUUSDT
NBISUSDT
NEARUSDT
NFLXUSDT
NIGHTUSDT
NOTUSDT
NVDAUSDT
OKBUSDT
ONDOUSDT
OPUSDT
OPENAIUSDT
ORCLUSDT
ORDIUSDT
PAXGUSDT
PENDLEUSDT
PEOPLEUSDT
PEPEUSDT
PIEVERSEUSDT
PIPPINUSDT
PLTRUSDT
POLUSDT
POPCATUSDT
POWERUSDT
PYTHUSDT
QNTUSDT
QQQUSDT
RAVEUSDT
RIVERUSDT
RKLBUSDT
ROSEUSDT
RUNEUSDT
SAMSUNGUSDT
SANDUSDT
SEIUSDT
SHIBUSDT
SILVERUSDT
SKHYUSDT
SNDKUSDT
SNXXUSDT
SOLUSDT
SOXLUSDT
SOXSUSDT
SPCXUSDT
SPYUSDT
STRKUSDT
STXUSDT
SUIUSDT
TECH100USDT
THETAUSDT
TIAUSDT
TRBUSDT
TRUMPUSDT
TRXUSDT
TSLAUSDT
TSMUSDT
TURBOUSDT
UNIUSDT
VETUSDT
WIFUSDT
WLDUSDT
WLFIUSDT
XAIUSDT
XLMUSDT
XMRUSDT
XRPUSDT
ZECUSDT
ZROUSDT
"""

BTCC_ALL = sorted(set(
    line.strip().upper()
    for line in BTCC_RAW.splitlines()
    if line.strip()
))

BTCC_EXCLUDED = {"BTCUSDT", "ETHUSDT"}

BTCC_PAIRS = [
    symbol for symbol in BTCC_ALL
    if symbol not in BTCC_EXCLUDED
]

WATCHLIST = [
    "MEW-USDT-SWAP",
    "BLUR-USDT-SWAP",
    "MOVE-USDT-SWAP",
    "FLOKI-USDT-SWAP",
    "RLS-USDT-SWAP",
    "GALA-USDT-SWAP"
]

st.title("🎯 Top Hunter 3.1")
st.caption(
    "BTCC Match Optimizer | OKX USDT perpetual market data | "
    "1-hour trend + 15-minute short entries"
)

session = requests.Session()
session.headers.update({"User-Agent": "TopHunter/3.1"})


# ============================================================
# SYMBOL MATCHING
# ============================================================

def btcc_to_okx(symbol):
    symbol = str(symbol).upper().strip()

    if not symbol.endswith("USDT"):
        return None

    base = symbol[:-4]

    if not base:
        return None

    return f"{base}-USDT-SWAP"


def okx_to_btcc(symbol):
    if not str(symbol).endswith("-USDT-SWAP"):
        return None

    base = str(symbol).replace("-USDT-SWAP", "")
    return base + "USDT"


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

        # Exclude only the exact BTC and ETH spot-style
        # USDT perpetual pairs. Keep related contracts.
        if symbol in [
            "BTC-USDT-SWAP",
            "ETH-USDT-SWAP"
        ]:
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
            "btcc_symbol": okx_to_btcc(symbol),
            "volume": volume,
            "price": price
        })

    markets.sort(
        key=lambda item: item["volume"],
        reverse=True
    )

    return markets


# ============================================================
# CANDLE DATA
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
def get_candles(symbol, bar="15m", pages=4):
    collected = []

    recent = get_json(
        "/api/v5/market/candles",
        {
            "instId": symbol,
            "bar": bar,
            "limit": str(RECENT_CANDLES)
        }
    )

    collected.extend(parse_candles(recent))

    if not collected:
        return pd.DataFrame()

    oldest = min(
        item["timestamp"] for item in collected
    )

    for _ in range(pages):
        try:
            older = get_json(
                "/api/v5/market/history-candles",
                {
                    "instId": symbol,
                    "bar": bar,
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

    data["change_15m"] = (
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

    data["ema9_distance"] = (
        (data["close"] / data["ema9"]) - 1
    ) * 100

    previous_close = data["close"].shift(1)

    true_range = pd.concat([
        data["high"] - data["low"],
        (data["high"] - previous_close).abs(),
        (data["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    data["atr"] = true_range.rolling(14).mean()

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
# 1-HOUR CONTEXT
# Only use hourly candles after they have closed.
# ============================================================

def add_hourly_context(data_15m, data_1h):
    if data_15m.empty or data_1h.empty:
        return data_15m

    hourly = add_indicators(data_1h.copy())

    hourly = hourly[[
        "timestamp", "close", "ema20", "ema50"
    ]].copy()

    hourly = hourly.rename(columns={
        "close": "hour_close",
        "ema20": "hour_ema20",
        "ema50": "hour_ema50"
    })

    # OKX timestamps mark the start of the candle.
    # Shift by one hour so the closed candle is only
    # available after its actual closing time.
    hourly["timestamp"] = (
        hourly["timestamp"] + 60 * 60 * 1000
    )

    merged = pd.merge_asof(
        data_15m.sort_values("timestamp"),
        hourly.sort_values("timestamp"),
        on="timestamp",
        direction="backward"
    )

    merged["hour_bearish"] = (
        (merged["hour_ema20"] < merged["hour_ema50"])
        & (merged["hour_close"] < merged["hour_ema20"])
    )

    merged["hour_weak"] = (
        (merged["hour_ema20"] < merged["hour_ema50"])
        | (merged["hour_close"] < merged["hour_ema20"])
    )

    return merged


# ============================================================
# ORIGINAL EARLY SHORT SIGNAL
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
# BREAKDOWN HUNTER
# ============================================================

def find_breakdown(row):
    required = [
        "previous_low", "ema9", "ema21",
        "rsi", "volume_ratio", "hour_weak"
    ]

    if any(pd.isna(row.get(key)) for key in required):
        return False

    return bool(
        row["close"] < row["previous_low"]
        and row["ema9"] < row["ema21"]
        and row["rsi"] < 55
        and row["volume_ratio"] >= 1.10
        and bool(row["hour_weak"])
    )


# ============================================================
# RESISTANCE HUNTER
# ============================================================

def find_resistance_rejection(row):
    required = [
        "previous_high", "resistance_gap",
        "rsi", "volume_ratio", "hour_weak",
        "upper_wick", "body"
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

    near_resistance = (
        0 <= row["resistance_gap"] <= 1.5
    )

    return bool(
        near_resistance
        and bearish_candle
        and 42 <= row["rsi"] <= 72
        and bool(row["hour_weak"])
    )


def find_resistance_approach(row):
    required = [
        "previous_high", "resistance_gap",
        "rsi", "hour_weak"
    ]

    if any(pd.isna(row.get(key)) for key in required):
        return False

    return bool(
        0 <= row["resistance_gap"] <= 1.5
        and 45 <= row["rsi"] <= 75
        and bool(row["hour_weak"])
    )


# ============================================================
# ENTRY PRICE CALCULATOR
# ============================================================

def calculate_short_setup(row, setup_type):
    current = float(row["close"])
    resistance = float(row["previous_high"])
    support = float(row["previous_low"])

    if current <= 0:
        return None

    if setup_type == "BREAKDOWN":
        entry = support * 1.001
        setup_description = "Breakdown retest"

    elif setup_type == "RESISTANCE":
        entry = resistance * 0.998
        setup_description = "Resistance rejection"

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

    if setup_type == "RESISTANCE":
        if find_resistance_rejection(row):
            status = (
                "ENTRY ZONE"
                if distance <= 0.35
                else "REJECTION CONFIRMED"
            )
        else:
            status = "WAIT FOR REJECTION"

    return {
        "setup": setup_type,
        "description": setup_description,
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
# CONFIDENCE RANKING
# ============================================================

def setup_confidence(row, setup_type):
    score = 0

    if bool(row.get("hour_weak", False)):
        score += 25

    if row["ema9"] < row["ema21"]:
        score += 15

    if row["close"] < row["ema21"]:
        score += 10

    if row["volume_ratio"] >= 1.5:
        score += 20
    elif row["volume_ratio"] >= 1.1:
        score += 12

    if setup_type == "BREAKDOWN":
        if row["close"] < row["previous_low"]:
            score += 25

    if setup_type == "RESISTANCE":
        if find_resistance_rejection(row):
            score += 25
        elif find_resistance_approach(row):
            score += 12

    return min(score, 100)


# ============================================================
# HISTORICAL TRADE SIMULATION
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

        # Conservative assumption: stop first.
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
# TRAINING AND VALIDATION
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

st.sidebar.header("BTCC scanner settings")

st.sidebar.metric(
    "BTCC eligible contracts",
    len(BTCC_PAIRS)
)

scan_mode = st.sidebar.radio(
    "Markets to scan",
    [
        "All matching BTCC pairs",
        "Top 40 by OKX volume",
        "Top 60 by OKX volume",
        "Top 100 by OKX volume"
    ],
    index=0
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
    "Estimated cost only. Actual BTCC fees, funding "
    "and execution costs may differ."
)

st.sidebar.write("**Trade parameters**")
st.sidebar.write("Trend timeframe: 1 hour")
st.sidebar.write("Entry timeframe: 15 minutes")
st.sidebar.write("Target: 2.0%")
st.sidebar.write("Stop: 1.0%")
st.sidebar.write("Maximum hold: 24 hours")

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
        with st.spinner("Loading OKX markets and matching BTCC contracts..."):
            markets = get_markets()

        if not markets:
            st.error("No eligible OKX USDT markets returned.")
            st.stop()

        btcc_lookup = {
            symbol: btcc_to_okx(symbol)
            for symbol in BTCC_PAIRS
        }

        okx_symbols = {
            market["symbol"] for market in markets
        }

        matching_btcc = [
            symbol for symbol, okx_symbol in btcc_lookup.items()
            if okx_symbol in okx_symbols
        ]

        unmatched_btcc = [
            symbol for symbol, okx_symbol in btcc_lookup.items()
            if okx_symbol not in okx_symbols
        ]

        matching_okx = [
            market for market in markets
            if market["symbol"] in {
                btcc_lookup[symbol]
                for symbol in matching_btcc
            }
        ]

        # Scan only matched BTCC pairs by default.
        if scan_mode == "All matching BTCC pairs":
            selected_markets = matching_okx

        elif scan_mode == "Top 40 by OKX volume":
            selected_markets = matching_okx[:40]

        elif scan_mode == "Top 60 by OKX volume":
            selected_markets = matching_okx[:60]

        else:
            selected_markets = matching_okx[:100]

        # Keep previous watchlist pairs in the scan when available.
        selected_symbols = {
            market["symbol"] for market in selected_markets
        }

        for market in matching_okx:
            if (
                market["symbol"] in WATCHLIST
                and market["symbol"] not in selected_symbols
            ):
                selected_markets.append(market)
                selected_symbols.add(market["symbol"])

        st.subheader("BTCC / OKX market matching")

        columns = st.columns(4)

        columns[0].metric(
            "BTCC contracts supplied",
            len(BTCC_ALL)
        )

        columns[1].metric(
            "Eligible after exclusions",
            len(BTCC_PAIRS)
        )

        columns[2].metric(
            "Matching OKX pairs",
            len(matching_btcc)
        )

        columns[3].metric(
            "Not matched on OKX",
            len(unmatched_btcc)
        )

        match_rows = []

        for market in matching_okx:
            match_rows.append({
                "BTCC Pair": market["btcc_symbol"],
                "OKX Contract": market["symbol"],
                "OKX 24h Volume": market["volume"],
                "OKX Price": market["price"]
            })

        match_df = pd.DataFrame(match_rows)

        if not match_df.empty:
            st.write("**Matched contracts**")
            st.dataframe(
                match_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download matched BTCC pairs",
                match_df.to_csv(index=False),
                file_name="top_hunter_31_btcc_matches.csv",
                mime="text/csv"
            )

        with st.expander(
            f"BTCC contracts not currently matched on OKX ({len(unmatched_btcc)})"
        ):
            st.write(", ".join(unmatched_btcc))

            unmatched_df = pd.DataFrame({
                "Unmatched BTCC Pair": unmatched_btcc
            })

            st.download_button(
                "Download unmatched BTCC pairs",
                unmatched_df.to_csv(index=False),
                file_name="top_hunter_31_unmatched_btcc.csv",
                mime="text/csv"
            )

        st.info(
            f"Scanning {len(selected_markets)} matched BTCC pairs. "
            "Both 15-minute and 1-hour data are being checked."
        )

        progress = st.progress(0)
        status = st.empty()

        training_history = []
        validation_trades = []
        market_data = {}
        total_bars = []
        errors = []
        short_setups = []

        for number, market in enumerate(selected_markets):
            symbol = market["symbol"]

            status.write(
                f"Scanning {symbol} ({number + 1}/{len(selected_markets)})"
            )

            try:
                raw_15m = get_candles(symbol, "15m", 4)

                if len(raw_15m) < 250:
                    errors.append(
                        f"{symbol}: insufficient 15m history"
                    )
                    continue

                raw_1h = get_candles(symbol, "1H", 1)

                if len(raw_1h) < 60:
                    errors.append(
                        f"{symbol}: insufficient 1h history"
                    )
                    continue

                data = add_indicators(raw_15m)
                data = add_hourly_context(data, raw_1h)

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

                if pd.isna(latest.get("hour_weak")):
                    continue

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

                    confidence = setup_confidence(
                        latest,
                        setup_type
                    )

                    candidate = {
                        "Pair": symbol,
                        "BTCC Pair": market["btcc_symbol"],
                        "Setup": setup_type,
                        "Status": setup["status"],
                        "Confidence": confidence,
                        "Current Price": setup["current"],
                        "Entry Low": setup["entry_low"],
                        "Ideal Entry": setup["entry"],
                        "Entry High": setup["entry_high"],
                        "Stop": setup["stop"],
                        "Target": setup["target"],
                        "Distance to Entry %": setup["distance"],
                        "Risk/Reward": setup["risk_reward"],
                        "RSI": float(latest["rsi"]),
                        "Volume Ratio": float(latest["volume_ratio"]),
                        "1h Bearish": bool(latest["hour_bearish"]),
                        "24h Volume": market["volume"]
                    }

                    short_setups.append(candidate)

            except Exception as error:
                errors.append(
                    f"{symbol}: {str(error)[:120]}"
                )

            progress.progress(
                (number + 1) / len(selected_markets)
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
            "Average 15m candles",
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
        # SHORT ENTRY OPPORTUNITIES
        # ====================================================

        st.subheader("🎯 BTCC short-entry opportunities")

        if short_setups:
            setup_df = pd.DataFrame(short_setups)

            setup_df = setup_df.sort_values(
                ["Confidence", "Distance to Entry %"],
                ascending=[False, True]
            )

            display_df = setup_df.copy()

            price_columns = [
                "Current Price", "Entry Low", "Ideal Entry",
                "Entry High", "Stop", "Target"
            ]

            for column in price_columns:
                display_df[column] = display_df[column].map(
                    lambda value: f"{value:.8g}"
                )

            for column in [
                "Confidence", "Distance to Entry %",
                "RSI", "Volume Ratio"
            ]:
                display_df[column] = display_df[column].map(
                    lambda value: round(float(value), 2)
                )

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download short-entry setups CSV",
                setup_df.to_csv(index=False),
                file_name="top_hunter_31_short_setups.csv",
                mime="text/csv"
            )

            breakdown_count = sum(
                item["Setup"] == "BREAKDOWN"
                for item in short_setups
            )

            resistance_count = sum(
                item["Setup"] == "RESISTANCE"
                for item in short_setups
            )

            columns = st.columns(2)

            columns[0].metric(
                "Breakdown setups",
                breakdown_count
            )

            columns[1].metric(
                "Resistance setups",
                resistance_count
            )

            st.subheader("Entry details")

            for item in setup_df.head(8).to_dict("records"):
                with st.expander(
                    f"{item['BTCC Pair']} — {item['Setup']} — "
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
                        "Confidence score",
                        f"{item['Confidence']}/100"
                    )

                    st.write(
                        f"**Entry zone:** "
                        f"{item['Entry Low']:.8g} – "
                        f"{item['Entry High']:.8g}"
                    )

                    st.write(
                        f"**Stop loss:** {item['Stop']:.8g}"
                    )

                    st.write(
                        f"**Target:** {item['Target']:.8g}"
                    )

                    st.write(
                        f"**Distance to entry:** "
                        f"{item['Distance to Entry %']:.2f}%"
                    )

                    st.write(
                        f"**Risk/reward:** "
                        f"1:{item['Risk/Reward']:.1f}"
                    )

        else:
            st.warning(
                "No qualifying breakdown or resistance setups "
                "were found in this scan."
            )

        # ====================================================
        # ORIGINAL HISTORICAL CANDIDATE COMPARISON
        # ====================================================

        st.subheader("Original early-short historical comparison")

        final_candidates = []

        for symbol, data in market_data.items():
            latest = data.iloc[-1]

            if not is_early_signal(latest):
                continue

            candidate = {
                **feature_record(latest, symbol),
                "price": float(latest["close"]),
                "entry_score": get_entry_score(latest)
            }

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

        if final_candidates:
            candidate_rows = []

            for item in final_candidates:
                candidate_rows.append({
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

            candidate_df = pd.DataFrame(candidate_rows)

            st.dataframe(
                candidate_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download historical candidates CSV",
                candidate_df.to_csv(index=False),
                file_name="top_hunter_31_historical_candidates.csv",
                mime="text/csv"
            )

        else:
            st.info(
                "No original early-short signals found in this scan."
            )

        # ====================================================
        # INDEPENDENT VALIDATION
        # ====================================================

        st.subheader("Independent validation — original strategy")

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

            speed_df = pd.DataFrame([
                {
                    "Target window": "Within 6 hours",
                    "Percentage": round(validation["within_6h"], 1)
                },
                {
                    "Target window": "Within 12 hours",
                    "Percentage": round(validation["within_12h"], 1)
                },
                {
                    "Target window": "Within 24 hours",
                    "Percentage": round(validation["within_24h"], 1)
                }
            ])

            st.write("**Original strategy target speed**")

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
                    "Independent baseline validation is available."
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
            "Top Hunter 3.1 uses OKX prices and candles as a proxy "
            "for BTCC markets. Matched contract names do not guarantee "
            "identical prices, liquidity, spreads or execution. "
            "Entry zones are estimates, not guaranteed fills. "
            "Confidence is a ranking score, not a probability. "
            "The original historical validation uses next-candle "
            "market entries and does NOT validate the new retest or "
            "resistance entry prices. Historical results do not "
            "include actual BTCC funding, slippage or execution "
            "differences. Hourly context is aligned only after "
            "completed hourly candles."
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
        "Choose your BTCC scan coverage and estimated round-trip "
        "cost, then press Run Top Hunter 3.1."
    )

    st.markdown(
        """
        **Version 3.1 features**

        - BTCC contract matching against OKX USDT perpetuals
        - All matching BTCC pairs scanned by default
        - Unmatched BTCC contracts reported separately
        - Breakdown Hunter for emerging downward moves
        - Resistance Hunter for bearish rejection opportunities
        - 1-hour trend confirmation
        - 15-minute entry detection
        - Estimated entry zone, stop and target
        - Confidence ranking for short setups
        - Original historical matching and validation retained
        """
    )
