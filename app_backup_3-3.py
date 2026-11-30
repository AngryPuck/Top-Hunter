import time
import requests
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# TOP HUNTER 3.3 — EARLY SHORT + DOWNSIDE ROOM
# Breakdown-first | 5m retest confirmation
# 15m setup | 1h confirmation | 4h trend
# ============================================================

st.set_page_config(
    page_title="Top Hunter 3.3",
    page_icon="🎯",
    layout="wide"
)

BASE_URL = "https://openapi.okx.com"
REQUEST_TIMEOUT = 15

TARGET_PCT = 2.0
STOP_PCT = 1.0
MAX_HOLD_BARS = 96                 # 24h on 15m baseline
TRAINING_SPLIT = 0.70
HISTORY_MATCHES = 50
BASELINE_HIT_RATE = 28.0
HISTORICAL_MARKET_LIMIT = 20

# 3.3 downside-room and exhaustion filters
A_MIN_DOWNSIDE_ROOM = 3.0
A_PLUS_MIN_DOWNSIDE_ROOM = 5.0
SUPPORT_LOOKBACK_4H = 60
BOTTOM_SUPPORT_BUFFER_PCT = 1.5

# Retest settings
RETEST_LOOKBACK_5M = 36
RETEST_MAX_WAIT_5M = 12
RETEST_TOUCH_BELOW_PCT = 0.35
RETEST_RECLAIM_ABOVE_PCT = 0.35
RETEST_CLOSE_BELOW_PCT = 0.05
RETEST_MIN_VOLUME_RATIO = 0.90

# Selective qualification thresholds
A_MIN_15M_VOLUME = 1.25
A_PLUS_MIN_15M_VOLUME = 1.50
A_MAX_15M_CLOSE_POSITION = 0.40
A_PLUS_MAX_15M_CLOSE_POSITION = 0.25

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

BTCC_CONTRACTS = [base + "-USDT-SWAP" for base in BTCC_BASES]

session = requests.Session()
session.headers.update({"User-Agent": "TopHunter/3.3"})

st.title("🎯 Top Hunter 3.3 — Early Short Precision")
st.caption(
    "BTCC-matched OKX pairs | 5m retest confirmation | "
    "15m breakdown | 1h confirmation | 4h trend"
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

    ticker_map = {item["instId"]: item for item in tickers}
    instrument_map = {item.get("instId"): item for item in instruments}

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

    markets.sort(key=lambda item: item["volume"], reverse=True)
    return markets, unavailable


def parse_candles(rows):
    parsed = []

    for row in rows:
        try:
            # OKX confirm=1 means the candle is closed.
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

    oldest = min(item["timestamp"] for item in collected)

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
            oldest = min(item["timestamp"] for item in new_items)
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

    for span in [9, 20, 21, 50]:
        data[f"ema{span}"] = data["close"].ewm(
            span=span, adjust=False
        ).mean()

    delta = data["close"].diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["rsi"] = (100 - (100 / (1 + rs))).fillna(50)
    data["change_pct"] = data["close"].pct_change() * 100

    data["previous_high"] = data["high"].rolling(20).max().shift(1)
    data["previous_low"] = data["low"].rolling(20).min().shift(1)
    data["previous_volume"] = data["volume"].rolling(20).mean().shift(1)

    data["volume_ratio"] = (
        data["volume"] / data["previous_volume"].replace(0, np.nan)
    )

    data["resistance_gap"] = (
        (data["previous_high"] / data["close"]) - 1
    ) * 100

    data["support_gap"] = (
        (data["close"] / data["previous_low"]) - 1
    ) * 100

    data["upper_wick"] = (
        data["high"] - data[["open", "close"]].max(axis=1)
    )
    data["body"] = (data["close"] - data["open"]).abs()
    data["lower_wick"] = (
        data[["open", "close"]].min(axis=1) - data["low"]
    )

    candle_range = (data["high"] - data["low"]).replace(0, np.nan)
    data["close_position"] = (
        (data["close"] - data["low"]) / candle_range
    )

    return data.replace([np.inf, -np.inf], np.nan)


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
# 15-MINUTE BREAKDOWN SETUP
# ============================================================

def find_breakdown(row):
    required = [
        "previous_low", "ema9", "ema21",
        "rsi", "volume_ratio", "close_position"
    ]

    if any(pd.isna(row.get(key)) for key in required):
        return False

    return bool(
        row["close"] < row["previous_low"]
        and row["ema9"] < row["ema21"]
        and row["close"] < row["ema21"]
        and row["rsi"] < 58
        and row["volume_ratio"] >= 1.10
        and row["close_position"] <= 0.55
    )


# Resistance is retained as a separate watchlist only.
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
    required = ["previous_high", "resistance_gap", "rsi"]
    if any(pd.isna(row.get(key)) for key in required):
        return False

    return bool(
        0 <= row["resistance_gap"] <= 1.5
        and 45 <= row["rsi"] <= 75
    )


# ============================================================
# 5-MINUTE REAL RETEST ENGINE
# ============================================================

def detect_retest(df, broken_level):
    """
    A valid breakdown retest requires:
      1. A 5m close below the broken support.
      2. A later return toward the broken level.
      3. No meaningful reclaim above resistance.
      4. A bearish rejection candle closing back below support.
      5. EMA bearish momentum and minimum volume confirmation.

    Only completed candles are supplied by get_candles().
    """

    empty = {
        "state": "WAITING",
        "confirmed": False,
        "description": "Waiting for breakdown / retest sequence",
        "entry_price": None,
        "rejection_high": None,
        "rsi": None,
        "volume_ratio": None,
        "retest_level": broken_level
    }

    if df.empty or len(df) < 30 or broken_level <= 0:
        empty["description"] = "Insufficient 5m data"
        return empty

    data = add_indicators(df).reset_index(drop=True)
    start = max(1, len(data) - RETEST_LOOKBACK_5M)

    # Find the most recent 5m close crossing below the broken level.
    breakdown_index = None

    for i in range(start, len(data)):
        previous = data.iloc[i - 1]
        current = data.iloc[i]

        if (
            previous["close"] >= broken_level
            and current["close"] < broken_level
        ):
            breakdown_index = i

    if breakdown_index is None:
        # If the 15m breakdown is already established, permit a recent
        # below-level candle as the start of the retest sequence.
        below = [
            i for i in range(start, len(data))
            if data.iloc[i]["close"] < broken_level
        ]
        if below:
            breakdown_index = below[-1]

    if breakdown_index is None:
        empty["description"] = "Breakdown not yet established on 5m"
        return empty

    wait_end = min(
        len(data),
        breakdown_index + RETEST_MAX_WAIT_5M + 1
    )

    saw_retest = False

    for i in range(breakdown_index + 1, wait_end):
        row = data.iloc[i]

        reclaim_limit = broken_level * (
            1 + RETEST_RECLAIM_ABOVE_PCT / 100
        )

        if row["close"] > reclaim_limit:
            return {
                **empty,
                "state": "INVALIDATED",
                "description": "Broken support reclaimed — setup invalidated"
            }

        touch_level = broken_level * (
            1 - RETEST_TOUCH_BELOW_PCT / 100
        )

        if row["high"] < touch_level:
            continue

        saw_retest = True

        close_limit = broken_level * (
            1 - RETEST_CLOSE_BELOW_PCT / 100
        )

        bearish_candle = (
            row["close"] < row["open"]
            and row["close"] < close_limit
            and row["upper_wick"] >= max(
                row["body"] * 0.50,
                row["close"] * 0.0003
            )
        )

        bearish_momentum = (
            row["ema9"] < row["ema21"]
            and row["close"] < row["ema9"]
        )

        volume_ratio = (
            float(row["volume_ratio"])
            if pd.notna(row["volume_ratio"]) else 0.0
        )

        volume_ok = volume_ratio >= RETEST_MIN_VOLUME_RATIO

        if bearish_candle and bearish_momentum and volume_ok:
            return {
                "state": "CONFIRMED",
                "confirmed": True,
                "description": "5m retest rejected — bearish close confirmed",
                "entry_price": float(row["close"]),
                "rejection_high": float(row["high"]),
                "rsi": float(row["rsi"]),
                "volume_ratio": volume_ratio,
                "retest_level": broken_level
            }

    if saw_retest:
        return {
            **empty,
            "state": "RETESTING",
            "description": "Retest touched — waiting for bearish rejection"
        }

    last = data.iloc[-1]
    if last["close"] < broken_level:
        return {
            **empty,
            "state": "WAITING",
            "description": "Below support — waiting for return to retest"
        }

    return {
        **empty,
        "state": "INVALIDATED",
        "description": "No valid retest sequence in the recent window"
    }


# ============================================================
# 3.3 — DOWNSIDE ROOM + BOTTOM-AVOIDANCE FILTERS
# ============================================================

def assess_4h_downside_room(raw_4h):
    """Estimate room to the nearest meaningful recent 4h swing low.

    Uses only completed candles supplied by the scanner. The support level is
    the lowest low in the lookback window excluding the latest candle, so the
    current candle cannot define its own support reference.
    """
    if raw_4h is None or len(raw_4h) < SUPPORT_LOOKBACK_4H + 2:
        return {"support": None, "room_pct": 0.0, "bottom_warning": True,
                "warning": "Insufficient 4h support history"}
    data = add_indicators(raw_4h).reset_index(drop=True)
    latest = data.iloc[-1]
    prior = data.iloc[-(SUPPORT_LOOKBACK_4H + 1):-1]
    support = float(prior["low"].min())
    price = float(latest["close"])
    room = max(0.0, (price / support - 1.0) * 100.0) if support > 0 else 0.0

    recent_low = float(prior.tail(20)["low"].min())
    near_support = price <= recent_low * (1 + BOTTOM_SUPPORT_BUFFER_PCT / 100)
    rsi = float(latest["rsi"])
    rsi_prior = float(data.iloc[-5]["rsi"])
    momentum_reversal = (rsi - rsi_prior) >= 8.0
    deeply_oversold_near_support = rsi < 32 and near_support
    bottom_warning = bool(deeply_oversold_near_support or (near_support and momentum_reversal))

    reasons = []
    if deeply_oversold_near_support:
        reasons.append("oversold near 4h support")
    if near_support and momentum_reversal:
        reasons.append("4h RSI rebound near support")
    warning = "; ".join(reasons) if reasons else "No strong 4h bottom warning"
    return {"support": support, "room_pct": room,
            "bottom_warning": bottom_warning, "warning": warning,
            "rsi": rsi, "near_support": bool(near_support)}


# ============================================================
# SELECTIVE A / A+ QUALIFICATION
# ============================================================

def close_position_value(row):
    value = row.get("close_position")
    if pd.isna(value):
        return 1.0
    return float(value)


def confidence_score(row, state_1h, state_4h, trigger, downside=None):
    score = 0

    if state_4h["bearish"]:
        score += 25
    elif state_4h["weak"]:
        score += 12

    if state_1h["bearish"]:
        score += 25
    elif state_1h["weak"]:
        score += 10

    if row["ema9"] < row["ema21"]:
        score += 10

    if row["close"] < row["ema21"]:
        score += 10

    if row["close"] < row["previous_low"]:
        score += 10

    if row["volume_ratio"] >= A_PLUS_MIN_15M_VOLUME:
        score += 10
    elif row["volume_ratio"] >= A_MIN_15M_VOLUME:
        score += 5

    if close_position_value(row) <= A_PLUS_MAX_15M_CLOSE_POSITION:
        score += 5

    if trigger["confirmed"]:
        score += 15

    downside = downside or {}
    room = float(downside.get("room_pct", 0.0))
    if room >= A_PLUS_MIN_DOWNSIDE_ROOM:
        score += 10
    elif room >= A_MIN_DOWNSIDE_ROOM:
        score += 5
    if downside.get("bottom_warning"):
        score -= 25

    return max(0, min(score, 100))


def classify_breakdown(row, state_1h, state_4h, trigger, downside=None):
    """Conservative grades: A/A+ require confirmed retest and clear downside."""
    downside = downside or {"room_pct": 0.0, "bottom_warning": True}
    if downside.get("bottom_warning") or not trigger["confirmed"]:
        return "B"

    volume = float(row["volume_ratio"])
    close_pos = close_position_value(row)
    room = float(downside.get("room_pct", 0.0))
    aligned = state_1h["bearish"] and state_4h["bearish"]

    if (aligned and room >= A_PLUS_MIN_DOWNSIDE_ROOM
            and volume >= A_PLUS_MIN_15M_VOLUME
            and close_pos <= A_PLUS_MAX_15M_CLOSE_POSITION):
        return "A+"

    if (aligned and room >= A_MIN_DOWNSIDE_ROOM
            and volume >= A_MIN_15M_VOLUME
            and close_pos <= A_MAX_15M_CLOSE_POSITION):
        return "A"

    return "B"


# ============================================================
# ENTRY / STOP / TARGET
# ============================================================

def calculate_breakdown_trade(row, trigger):
    current = float(row["close"])
    support = float(row["previous_low"])

    if current <= 0 or support <= 0:
        return None

    # Before confirmation, show the retest level as a planning level.
    # After confirmation, use the actual completed rejection candle close.
    if trigger["confirmed"] and trigger["entry_price"]:
        entry = float(trigger["entry_price"])
        description = "Confirmed 5m rejection close"
    else:
        entry = support
        description = "Broken support retest level — not an entry"

    if entry <= 0:
        return None

    # Use the rejection high as a structural stop when confirmed,
    # but cap the stop distance to avoid excessively wide setups.
    percentage_stop = entry * (1 + STOP_PCT / 100)

    if trigger["confirmed"] and trigger["rejection_high"]:
        structural_stop = float(trigger["rejection_high"]) * 1.001
        stop = min(max(structural_stop, entry * 1.002), percentage_stop)
    else:
        stop = percentage_stop

    risk_pct = (stop / entry - 1) * 100
    target = entry * (1 - TARGET_PCT / 100)
    reward_pct = (entry / target - 1) * 100
    risk_reward = reward_pct / risk_pct if risk_pct > 0 else 0

    distance = abs(entry / current - 1) * 100

    if trigger["confirmed"]:
        status = "RETEST REJECTED — ENTRY CANDIDATE"
    elif trigger["state"] == "RETESTING":
        status = "RETEST IN PROGRESS — WAIT"
    elif trigger["state"] == "INVALIDATED":
        status = "INVALIDATED — AVOID"
    else:
        status = "WAIT FOR 5m RETEST"

    return {
        "description": description,
        "current": current,
        "support": support,
        "entry": entry,
        "entry_low": support * (1 - RETEST_TOUCH_BELOW_PCT / 100),
        "entry_high": support * (1 + RETEST_RECLAIM_ABOVE_PCT / 100),
        "stop": stop,
        "target": target,
        "distance": distance,
        "risk_pct": risk_pct,
        "reward_pct": reward_pct,
        "risk_reward": risk_reward,
        "status": status
    }


# ============================================================
# ORIGINAL 15m HISTORICAL BASELINE — RETAINED FOR COMPARISON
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

    for index in range(entry_index, end_index):
        candle = data.iloc[index]
        high = float(candle["high"])
        low = float(candle["low"])

        adverse = (high / entry - 1) * 100
        adverse_max = max(adverse_max, adverse)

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
# HISTORICAL RETEST STRATEGY TEST
# Uses 5m candles aggregated into 15m setup candles.
# This tests the actual breakdown -> retest -> rejection sequence.
# ============================================================

def resample_5m_to_15m(data_5m):
    if data_5m.empty:
        return pd.DataFrame()

    work = data_5m.copy()
    work["datetime"] = pd.to_datetime(
        work["timestamp"], unit="ms", utc=True
    )
    work = work.set_index("datetime").sort_index()

    result = work.resample(
        "15min", label="left", closed="left"
    ).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).dropna()

    result = result.reset_index()
    result["timestamp"] = (
        result["datetime"].astype("int64") // 10**6
    )
    return result[[
        "timestamp", "open", "high", "low", "close", "volume"
    ]].reset_index(drop=True)


def find_historical_retest_entry(data5, support, start_index, max_wait=12):
    """
    Returns a simulated entry index and price only after a real
    post-breakdown retest rejection has completed.
    """

    end = min(len(data5), start_index + max_wait + 1)
    saw_touch = False

    for i in range(start_index, end):
        row = data5.iloc[i]

        if row["close"] > support * (
            1 + RETEST_RECLAIM_ABOVE_PCT / 100
        ):
            return None

        if row["high"] < support * (
            1 - RETEST_TOUCH_BELOW_PCT / 100
        ):
            continue

        saw_touch = True

        close_limit = support * (
            1 - RETEST_CLOSE_BELOW_PCT / 100
        )

        bearish_candle = (
            row["close"] < row["open"]
            and row["close"] < close_limit
            and row["upper_wick"] >= max(
                row["body"] * 0.50,
                row["close"] * 0.0003
            )
        )

        bearish_momentum = (
            row["ema9"] < row["ema21"]
            and row["close"] < row["ema9"]
        )

        volume_ratio = (
            float(row["volume_ratio"])
            if pd.notna(row["volume_ratio"]) else 0.0
        )

        if (
            bearish_candle
            and bearish_momentum
            and volume_ratio >= RETEST_MIN_VOLUME_RATIO
        ):
            return {
                "index": i,
                "entry": float(row["close"]),
                "rejection_high": float(row["high"])
            }

    return None


def test_5m_trade(data5, entry_index, entry):
    end_index = min(entry_index + 288, len(data5))
    if end_index - entry_index < 288 or entry <= 0:
        return None

    # Mirror the live structural stop, with a 1% maximum stop distance.
    rejection_high = float(data5.iloc[entry_index]["high"])
    stop = min(
        max(rejection_high * 1.001, entry * 1.002),
        entry * (1 + STOP_PCT / 100)
    )
    target = entry * (1 - TARGET_PCT / 100)

    adverse_max = 0.0

    for i in range(entry_index + 1, end_index):
        candle = data5.iloc[i]
        high = float(candle["high"])
        low = float(candle["low"])
        adverse_max = max(
            adverse_max,
            (high / entry - 1) * 100
        )

        if high >= stop:
            return {
                "outcome": "STOP",
                "gross_return": (entry - stop) / entry * 100,
                "adverse": adverse_max,
                "duration": (i - entry_index) * 5,
                "target_time": None
            }

        if low <= target:
            minutes = (i - entry_index) * 5
            return {
                "outcome": "TARGET",
                "gross_return": TARGET_PCT,
                "adverse": adverse_max,
                "duration": minutes,
                "target_time": minutes
            }

    exit_price = float(data5.iloc[end_index - 1]["close"])
    gross = (entry - exit_price) / entry * 100

    return {
        "outcome": "TIMEOUT",
        "gross_return": gross,
        "adverse": adverse_max,
        "duration": 1440,
        "target_time": None
    }


def collect_retest_backtest(data5, symbol):
    """
    Walk-forward event test:
      - Build 15m candles from historical 5m data.
      - Identify completed 15m breakdowns.
      - Only inspect subsequent 5m candles for retest/rejection.
      - Enter at the completed rejection candle close.
      - Evaluate the next 24 hours.
    """

    if data5.empty or len(data5) < 500:
        return []

    five = add_indicators(data5).reset_index(drop=True)
    fifteen_raw = resample_5m_to_15m(data5)
    if len(fifteen_raw) < 80:
        return []

    fifteen = add_indicators(fifteen_raw).reset_index(drop=True)
    trades = []
    next_allowed_time = -1

    for i in range(25, len(fifteen) - 2):
        setup = fifteen.iloc[i]

        if not find_breakdown(setup):
            continue

        setup_end_time = int(setup["timestamp"]) + 15 * 60 * 1000

        future_indices = five.index[
            five["timestamp"] >= setup_end_time
        ].tolist()

        if not future_indices:
            continue

        start_index = future_indices[0]

        if start_index < next_allowed_time:
            continue

        retest = find_historical_retest_entry(
            five,
            float(setup["previous_low"]),
            start_index,
            RETEST_MAX_WAIT_5M
        )

        if retest is None:
            continue

        entry_index = retest["index"]
        result = test_5m_trade(
            five,
            entry_index,
            retest["entry"]
        )

        if result is None:
            continue

        result["symbol"] = symbol
        result["signal_time"] = int(setup["timestamp"])
        result["entry_time"] = int(five.iloc[entry_index]["timestamp"])
        result["entry"] = retest["entry"]
        result["setup_volume_ratio"] = float(setup["volume_ratio"])
        trades.append(result)

        next_allowed_time = entry_index + 288

    return trades


# ============================================================
# HISTORICAL MATCHING — ORIGINAL BASELINE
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

    ranked = [
        (signal_distance(current, trade), trade)
        for trade in history
    ]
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

    target_time = (
        float(np.mean([item["target_time"] for item in target_items]))
        if target_items else None
    )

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


# ============================================================
# REPORTING
# ============================================================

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


def show_summary(title, summary):
    st.markdown(f"**{title}**")
    if not summary:
        st.info("Not enough complete historical trades for a summary.")
        return

    cols = st.columns(4)
    cols[0].metric("Trades", summary["trades"])
    cols[1].metric("Target rate", f'{summary["target_rate"]:.1f}%')
    cols[2].metric("Stop rate", f'{summary["stop_rate"]:.1f}%')
    cols[3].metric("Timeouts", summary["timeouts"])

    cols = st.columns(4)
    cols[0].metric("Average adverse", f'{summary["adverse"]:.2f}%')
    cols[1].metric("Average duration", f'{summary["duration"]:.0f} min')
    cols[2].metric("Gross average", f'{summary["gross_average"]:+.3f}%')
    cols[3].metric("Estimated net average", f'{summary["net_average"]:+.3f}%')


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("Top Hunter 3.3 settings")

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
    "Estimated cost only. Actual BTCC fees, funding, slippage "
    "and execution costs may differ."
)

st.sidebar.write("**Timeframe roles**")
st.sidebar.write("4h: Major trend + support room + bottom avoidance")
st.sidebar.write("1h: Selective trend confirmation")
st.sidebar.write("15m: Breakdown setup")
st.sidebar.write("5m: Actual retest and rejection")

st.sidebar.write("**Trade parameters**")
st.sidebar.write(f"Target: {TARGET_PCT:.1f}%")
st.sidebar.write(f"Maximum stop: {STOP_PCT:.1f}%")
st.sidebar.write("Maximum historical hold: 24 hours")

st.sidebar.write("**Entry discipline**")
st.sidebar.write("A/A+ require confirmed 5m retest, bearish 4h + 1h, and >=3% downside room.")
st.sidebar.write("A+ requires >=5% downside room. Bottom warnings block A/A+.")
st.sidebar.write("B = monitor only.")
st.sidebar.write("Resistance = separate watchlist.")

run_scan = st.button(
    "🚀 Run Top Hunter 3.3",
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
            "Scanning all four timeframes."
        )

        progress = st.progress(0)
        status = st.empty()

        breakdown_setups = []
        resistance_watchlist = []
        scan_errors = []
        market_history = []
        training_trades = []
        validation_trades = []
        retest_training = []
        retest_validation = []
        scanned_count = 0

        historical_symbols = {
            item["symbol"] for item in markets[:historical_limit]
        }

        for number, market in enumerate(markets):
            symbol = market["symbol"]
            status.write(
                f"Checking {symbol} ({number + 1}/{len(markets)})"
            )

            try:
                raw_5m = get_candles(symbol, "5m", limit=120)
                raw_15m = get_candles(symbol, "15m", limit=300)
                raw_1h = get_candles(symbol, "1H", limit=120)
                raw_4h = get_candles(symbol, "4H", limit=120)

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
                downside = assess_4h_downside_room(raw_4h)

                if state_1h is None or state_4h is None:
                    scan_errors.append(
                        f"{symbol}: timeframe indicators unavailable"
                    )
                    continue

                latest = data_15m.iloc[-1]

                required = [
                    "previous_high", "previous_low",
                    "resistance_gap", "rsi",
                    "ema9", "ema21", "volume_ratio",
                    "close_position"
                ]

                if any(pd.isna(latest.get(key)) for key in required):
                    continue

                scanned_count += 1

                # Historical analysis for the selected highest-volume pairs.
                if symbol in historical_symbols:
                    historical_15m = get_candles(
                        symbol, "15m", limit=300, history_pages=4
                    )

                    if len(historical_15m) >= 400:
                        historical_15m = add_indicators(historical_15m)
                        split = int(
                            len(historical_15m) * TRAINING_SPLIT
                        )

                        training_trades.extend(
                            collect_segment_trades(
                                historical_15m, symbol, 25, split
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

                    # Dedicated historical 5m retest simulation.
                    historical_5m = get_candles(
                        symbol, "5m", limit=300, history_pages=4
                    )

                    if len(historical_5m) >= 500:
                        retest_trades = collect_retest_backtest(
                            historical_5m, symbol
                        )

                        if retest_trades:
                            # Chronological split by entry timestamp.
                            retest_trades.sort(
                                key=lambda x: x["entry_time"]
                            )
                            cut = int(
                                len(retest_trades) * TRAINING_SPLIT
                            )
                            retest_training.extend(retest_trades[:cut])
                            retest_validation.extend(retest_trades[cut:])

                # Primary strategy: breakdown hunter only.
                if find_breakdown(latest):
                    support = float(latest["previous_low"])
                    trigger = detect_retest(raw_5m, support)

                    trade = calculate_breakdown_trade(
                        latest, trigger
                    )

                    if trade:
                        grade = classify_breakdown(
                            latest,
                            state_1h,
                            state_4h,
                            trigger,
                            downside
                        )

                        confidence = confidence_score(
                            latest,
                            state_1h,
                            state_4h,
                            trigger,
                            downside
                        )

                        # A/A+ are only possible with an actual 5m rejection.
                        eligible = (
                            grade in ["A", "A+"]
                            and trigger["confirmed"]
                            and not downside["bottom_warning"]
                            and downside["room_pct"] >= A_MIN_DOWNSIDE_ROOM
                            and trade["risk_reward"] >= 1.5
                        )

                        if grade in ["A", "A+"] and not eligible:
                            grade = "B"

                        if trigger["state"] == "INVALIDATED":
                            grade = "REJECTED"

                        breakdown_setups.append({
                            "Pair": symbol,
                            "Grade": grade,
                            "Eligible": "YES" if eligible else "NO",
                            "Setup": "BREAKDOWN",
                            "Status": trade["status"],
                            "Confidence Score": confidence,
                            "Current Price": trade["current"],
                            "Broken Support": trade["support"],
                            "Entry Zone Low": trade["entry_low"],
                            "Entry Zone High": trade["entry_high"],
                            "Ideal Entry": trade["entry"],
                            "Stop": trade["stop"],
                            "Target": trade["target"],
                            "Risk %": trade["risk_pct"],
                            "Reward %": trade["reward_pct"],
                            "Risk/Reward": trade["risk_reward"],
                            "Distance to Entry %": trade["distance"],
                            "4h Support": downside["support"],
                            "Downside Room %": round(downside["room_pct"], 2),
                            "4h Bottom Warning": downside["warning"],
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
                            "5m Retest State": trigger["state"],
                            "5m Trigger": trigger["description"],
                            "5m RSI": trigger["rsi"],
                            "5m Volume Ratio": trigger["volume_ratio"],
                            "15m RSI": float(latest["rsi"]),
                            "15m Volume Ratio": float(latest["volume_ratio"]),
                            "15m Close Position": close_position_value(latest),
                            "24h OKX Volume": market["volume"]
                        })

                # Secondary resistance watchlist — never A/A+ trade-qualified.
                if (
                    find_resistance_rejection(latest)
                    or find_resistance_approach(latest)
                ):
                    resistance_watchlist.append({
                        "Pair": symbol,
                        "Type": (
                            "REJECTION"
                            if find_resistance_rejection(latest)
                            else "APPROACH"
                        ),
                        "Status": "WATCHLIST ONLY — NOT ENTRY QUALIFIED",
                        "Current Price": float(latest["close"]),
                        "Resistance": float(latest["previous_high"]),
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
                        "15m RSI": float(latest["rsi"])
                    })

                # Original historical early-short comparison retained.
                if (
                    symbol in historical_symbols
                    and is_early_signal(latest)
                    and training_trades
                ):
                    current = feature_record(latest, symbol)
                    match = historical_match(current, training_trades)
                    if match:
                        current.update(match)
                        market_history.append(current)

            except Exception as error:
                scan_errors.append(
                    f"{symbol}: {str(error)[:120]}"
                )

            progress.progress((number + 1) / len(markets))
            time.sleep(0.05)

        progress.progress(1.0)
        status.success("Top Hunter 3.3 scan complete.")

        # ====================================================
        # PAIR COVERAGE
        # ====================================================

        st.subheader("BTCC pair coverage")
        cols = st.columns(4)
        cols[0].metric("BTCC pairs supplied", len(BTCC_CONTRACTS))
        cols[1].metric("Live OKX matches", len(markets))
        cols[2].metric("Successfully scanned", scanned_count)
        cols[3].metric(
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
        # PRIMARY BREAKDOWN RESULTS
        # ====================================================

        st.subheader("🎯 Precision breakdown opportunities")

        if breakdown_setups:
            setup_df = pd.DataFrame(breakdown_setups)

            grade_order = {
                "A+": 0,
                "A": 1,
                "B": 2,
                "C": 3,
                "REJECTED": 4
            }
            setup_df["_grade_order"] = (
                setup_df["Grade"].map(grade_order).fillna(5)
            )
            setup_df = setup_df.sort_values(
                ["_grade_order", "Confidence Score",
                 "Distance to Entry %"],
                ascending=[True, False, True]
            ).drop(columns=["_grade_order"])

            display_df = setup_df.copy()

            for column in [
                "Current Price", "Broken Support",
                "Entry Zone Low", "Entry Zone High",
                "Ideal Entry", "Stop", "Target"
            ]:
                display_df[column] = display_df[column].map(
                    lambda value: (
                        f"{value:.8g}" if pd.notna(value) else "N/A"
                    )
                )

            for column in [
                "Confidence Score", "Risk %", "Reward %",
                "Risk/Reward", "Distance to Entry %",
                "5m RSI", "5m Volume Ratio",
                "15m RSI", "15m Volume Ratio",
                "15m Close Position"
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
                "Download 3.2 breakdown setups CSV",
                setup_df.to_csv(index=False),
                file_name="top_hunter_33_breakdown_setups.csv",
                mime="text/csv"
            )

            cols = st.columns(4)
            cols[0].metric(
                "A+ setups",
                sum(x["Grade"] == "A+" for x in breakdown_setups)
            )
            cols[1].metric(
                "A setups",
                sum(x["Grade"] == "A" for x in breakdown_setups)
            )
            cols[2].metric(
                "B / monitor",
                sum(x["Grade"] == "B" for x in breakdown_setups)
            )
            cols[3].metric(
                "Confirmed 5m retests",
                sum(
                    x["5m Retest State"] == "CONFIRMED"
                    for x in breakdown_setups
                )
            )

            st.subheader("Detailed breakdown levels")

            for item in setup_df.head(15).to_dict("records"):
                with st.expander(
                    f"{item['Grade']} — {item['Pair']} — {item['Status']}"
                ):
                    cols = st.columns(3)
                    cols[0].metric(
                        "Current price", f"{item['Current Price']:.8g}"
                    )
                    cols[1].metric(
                        "Ideal entry", f"{item['Ideal Entry']:.8g}"
                    )
                    cols[2].metric(
                        "Confidence score",
                        f"{item['Confidence Score']}/100"
                    )

                    st.write(
                        f"**Broken support:** {item['Broken Support']:.8g}"
                    )
                    st.write(
                        f"**Retest zone:** {item['Entry Zone Low']:.8g} – "
                        f"{item['Entry Zone High']:.8g}"
                    )
                    st.write(f"**Stop:** {item['Stop']:.8g}")
                    st.write(f"**Target:** {item['Target']:.8g}")
                    st.write(
                        f"**Risk/reward:** {item['Risk/Reward']:.2f}:1"
                    )
                    st.write(
                        f"**4h:** {item['4h Trend']} | "
                        f"**1h:** {item['1h Trend']}"
                    )
                    st.write(
                        f"**4h support:** {item['4h Support']:.8g} | "
                        f"**Downside room:** {item['Downside Room %']:.2f}%"
                    )
                    st.write(f"**Bottom warning:** {item['4h Bottom Warning']}")
                    st.write(
                        f"**5m retest:** {item['5m Trigger']}"
                    )
                    st.write(
                        f"**Trade eligible:** {item['Eligible']}"
                    )

            st.caption(
                "A/A+ labels are rule-based qualification grades, not "
                "statistical win probabilities. Only confirmed retest "
                "rejections with at least 1.5:1 projected reward/risk "
                "can be marked eligible."
            )

        else:
            st.warning(
                "No 15m breakdown setups met the current detection rules."
            )

        # ====================================================
        # RESISTANCE SECONDARY WATCHLIST
        # ====================================================

        st.subheader("Secondary resistance watchlist")

        if resistance_watchlist:
            resistance_df = pd.DataFrame(resistance_watchlist)
            st.dataframe(
                resistance_df,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "Download resistance watchlist CSV",
                resistance_df.to_csv(index=False),
                file_name="top_hunter_33_resistance_watchlist.csv",
                mime="text/csv"
            )
        else:
            st.info("No secondary resistance-watchlist setups found.")

        # ====================================================
        # HISTORICAL EARLY-SHORT COMPARISON
        # ====================================================

        st.subheader("Historical early-short comparison — original baseline")

        if market_history:
            market_history.sort(
                key=lambda x: x["suitability"],
                reverse=True
            )

            history_df = pd.DataFrame([{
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
                    if item["target_time"] is not None else "N/A"
                )
            } for item in market_history])

            st.dataframe(
                history_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download historical comparison CSV",
                history_df.to_csv(index=False),
                file_name="top_hunter_33_historical_candidates.csv",
                mime="text/csv"
            )
        else:
            st.info(
                "No current historical early-short comparison candidates."
            )

        # ====================================================
        # ORIGINAL BASELINE VALIDATION
        # ====================================================

        st.subheader("Original 15m baseline validation")
        validation = summarize_trades(validation_trades, cost_pct)
        show_summary(
            "15m next-candle market-entry baseline",
            validation
        )

        if validation:
            st.caption(
                "This is retained for comparison only. It does not "
                "validate the new retest-entry method."
            )

        # ====================================================
        # ACTUAL RETEST STRATEGY BACKTEST
        # ====================================================

        st.subheader("5m retest strategy — historical simulation (actual retest entries)")

        retest_train_summary = summarize_trades(
            retest_training, cost_pct
        )
        retest_validation_summary = summarize_trades(
            retest_validation, cost_pct
        )

        show_summary(
            "Retest strategy — training segment",
            retest_train_summary
        )
        show_summary(
            "Retest strategy — chronological validation segment",
            retest_validation_summary
        )

        if retest_validation_summary:
            if retest_validation_summary["trades"] < 30:
                st.warning(
                    "The retest validation sample is small. Treat results "
                    "as preliminary; do not infer a reliable win rate yet."
                )
            else:
                st.info(
                    "The retest validation is chronologically separated "
                    "from its training segment, but remains a limited "
                    "historical sample and is not a guarantee of live results."
                )
        else:
            st.warning(
                "Not enough complete 5m retest trades for independent "
                "validation. More historical candles or additional scans "
                "will be needed before judging the strategy."
            )

        if retest_training or retest_validation:
            retest_all = retest_training + retest_validation
            retest_detail = pd.DataFrame(retest_all)
            # Show the actual simulated events, not only aggregate summaries.
            if not retest_detail.empty:
                retest_detail["Segment"] = (
                    ["TRAINING"] * len(retest_training)
                    + ["VALIDATION"] * len(retest_validation)
                )
                for time_column in ["signal_time", "entry_time"]:
                    if time_column in retest_detail.columns:
                        retest_detail[time_column] = pd.to_datetime(
                            retest_detail[time_column], unit="ms", utc=True
                        )
                st.markdown("**Individual historical 5m retest trades**")
                st.dataframe(
                    retest_detail.sort_values("entry_time", ascending=False),
                    use_container_width=True,
                    hide_index=True
                )
            st.download_button(
                "Download 5m retest backtest trades CSV",
                retest_detail.to_csv(index=False),
                file_name="top_hunter_33_retest_backtest.csv",
                mime="text/csv"
            )

        # ====================================================
        # IMPORTANT NOTES
        # ====================================================

        st.caption(
            "Top Hunter 3.3 scans BTCC-matched instruments using OKX "
            "USDT perpetual market data. 4h and 1h provide trend context; "
            "15m identifies breakdowns; 5m must show a breakdown/retest/"
            "rejection sequence before A/A+ qualification. A requires at "
            "least 3% estimated room to recent 4h support and A+ requires "
            "at least 5%; both require bearish 4h and 1h alignment. A 4h "
            "bottom warning blocks A/A+. B setups are "
            "monitor-only. Resistance setups are a separate watchlist. "
            "Confidence scores and grades are not probabilities. The "
            "historical retest simulation aggregates 5m candles into 15m "
            "setup candles, then tests subsequent 5m retests. It uses "
            "limited downloaded history, fixed target/stop assumptions, "
            "conservative stop-first handling, and does not fully model "
            "BTCC execution, funding, slippage, spread or liquidation. "
            "Backtest results are preliminary and must be checked against "
            "paper/live signal logs before copy-trading use."
        )

    except Exception as error:
        st.error(f"Scanner error: {str(error)}")

else:
    st.info(
        "Press Run Top Hunter 3.3 to scan your matched BTCC pairs "
        "for selective breakdown-and-retest short setups."
    )

    st.markdown(
        """
        **Top Hunter 3.3 — Early Short Precision**

        - BTCC-matched OKX USDT perpetual contracts
        - 4-hour major trend, nearest support and downside-room estimate
        - Bottom-avoidance warning near established 4h support
        - 1-hour bearish confirmation required for A/A+
        - A requires >=3% downside room; A+ requires >=5%
        - 15-minute breakdown detection
        - Actual 5-minute breakdown → retest → rejection sequence
        - A+ / A / B / rejected qualification
        - A/A+ require confirmed 5m retest rejection
        - Minimum 1.5:1 projected reward/risk for entry eligibility
        - Resistance setups retained as a separate watchlist
        - Original 15m baseline retained for comparison
        - Dedicated 5m retest historical simulation
        - CSV exports for setups, watchlist and backtest trades
        """
    )
