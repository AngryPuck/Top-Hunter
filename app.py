import time
import os
import hashlib
from datetime import datetime, timezone
import requests
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# TOP HUNTER 3.6 — PRECISION BREAKDOWN + TOPPING + SPIKE HUNTER
# 15m breakdowns + 15m/4h topping detection + live 5m retest check
# 5m is a live entry-timing aid only; no 5m historical simulation
# ============================================================

st.set_page_config(
    page_title="Top Hunter 3.6",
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

# 3.6 precision / persistence settings
SIGNAL_LOG_FILE = "top_hunter_3_6_paper_signals.csv"
ACTUAL_LOG_FILE = "top_hunter_3_6_actual_trades.csv"
ENTRY_RETEST_BAND_PCT = 0.35
MAX_CHASE_DISTANCE_PCT = 0.75
EXHAUSTION_15M_LOOKBACK = 8
PAPER_MAX_HOLD_HOURS = 24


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
session.headers.update({"User-Agent": "TopHunter/3.6"})

st.title("🎯 Top Hunter 3.6 — Precision Breakdown + Topping + Spike Hunter")
st.caption(
    "BTCC-matched OKX pairs | breakdowns | topping detection | 10%+/20%+ spike exhaustion | live 5m retest confirmation"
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


def confidence_score(row, state_1h, state_4h, downside=None):
    score = 0
    if state_4h["bearish"]: score += 25
    elif state_4h["weak"]: score += 12
    if state_1h["bearish"]: score += 25
    elif state_1h["weak"]: score += 10
    if row["ema9"] < row["ema21"]: score += 10
    if row["close"] < row["ema21"]: score += 10
    if row["close"] < row["previous_low"]: score += 10
    if row["volume_ratio"] >= A_PLUS_MIN_15M_VOLUME: score += 10
    elif row["volume_ratio"] >= A_MIN_15M_VOLUME: score += 5
    if close_position_value(row) <= A_PLUS_MAX_15M_CLOSE_POSITION: score += 5
    downside = downside or {}
    room = float(downside.get("room_pct", 0.0))
    if room >= A_PLUS_MIN_DOWNSIDE_ROOM: score += 10
    elif room >= A_MIN_DOWNSIDE_ROOM: score += 5
    if downside.get("bottom_warning"): score -= 25
    return max(0, min(score, 100))


def classify_breakdown(row, state_1h, state_4h, downside=None):
    """Rule-based breakdown grade; no 5m retest gate."""
    downside = downside or {"room_pct": 0.0, "bottom_warning": True}
    if downside.get("bottom_warning"):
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


def calculate_breakdown_trade(row, atr_pct_value=None):
    """Build a retest-first short plan instead of chasing the breakdown close."""
    current = float(row["close"])
    support = float(row["previous_low"])
    if current <= 0 or support <= 0:
        return None

    # Broken support becomes potential resistance. Wait for a retest from below.
    band_pct = min(0.55, max(0.18, float(atr_pct_value) * 0.18 if atr_pct_value else ENTRY_RETEST_BAND_PCT))
    entry_low = support * (1 - band_pct / 100)
    entry_high = support * (1 + band_pct / 100)
    entry = support * (1 + min(0.12, band_pct * 0.25) / 100)
    stop = max(entry_high * 1.006, entry * 1.010)
    target = entry * (1 - TARGET_PCT / 100)
    risk_pct = (stop / entry - 1) * 100
    reward_pct = (entry / target - 1) * 100
    distance = (current / entry - 1) * 100
    chased = current < entry_low * (1 - MAX_CHASE_DISTANCE_PCT / 100)
    reclaimed = current > entry_high * 1.003
    if chased:
        status = "WAIT — PRICE TOO EXTENDED BELOW RETEST ZONE"
    elif reclaimed:
        status = "INVALIDATED — BROKEN SUPPORT RECLAIMED"
    elif current < entry_low:
        status = "WAIT FOR PULLBACK TO BROKEN SUPPORT"
    else:
        status = "ENTRY ZONE ACTIVE — REQUIRE 5m RETEST CONFIRMATION"

    return {
        "description": "Retest of broken 15m support as resistance",
        "current": current, "support": support,
        "entry": entry, "entry_low": entry_low,
        "entry_high": entry_high,
        "stop": stop, "target": target,
        "distance": distance, "risk_pct": risk_pct,
        "reward_pct": reward_pct,
        "risk_reward": reward_pct / risk_pct if risk_pct else 0,
        "chased": chased, "reclaimed": reclaimed,
        "status": status
    }


# ============================================================
# 15m + 4h TOPPING / ROLLOVER ENGINE
# ============================================================

def evaluate_topping_setup(raw_15m, raw_4h):
    """Scores a potential market top using both completed 15m and 4h candles.

    This is an exhaustion/rollover detector, not a claim that a top is certain.
    Early setups remain WATCH until the 15m candle confirms a local breakdown.
    """
    result = {"grade": "—", "score": 0, "status": "NO TOPPING SETUP",
              "entry": None, "stop": None, "target": None,
              "trigger": None, "price": None, "s15": 0, "s4": 0,
              "reasons": ""}
    if raw_15m is None or raw_4h is None or len(raw_15m) < 45 or len(raw_4h) < 35:
        return result
    d15 = add_indicators(raw_15m).reset_index(drop=True)
    d4 = add_indicators(raw_4h).reset_index(drop=True)
    a = d15.iloc[-1]
    b = d4.iloc[-1]
    prev15 = d15.iloc[-2]
    prev4 = d4.iloc[-2]
    if any(pd.isna(a.get(k)) for k in ["previous_high", "rsi", "ema9", "ema21", "volume_ratio", "upper_wick", "body", "close_position"]):
        return result
    if any(pd.isna(b.get(k)) for k in ["previous_high", "rsi", "ema9", "ema21", "upper_wick", "body"]):
        return result

    reasons=[]; s15=0; s4=0
    price=float(a["close"])
    high15=float(d15.iloc[-25:-1]["high"].max())
    high4=float(d4.iloc[-31:-1]["high"].max())
    gap15=max(0.0,(high15/price-1)*100) if price else 999
    gap4=max(0.0,(high4/float(b["close"])-1)*100) if float(b["close"]) else 999

    # 15m: proximity to recent high, rejection, momentum rollover, volume.
    if float(a["high"]) >= high15*0.997 or gap15 <= 1.25:
        s15 += 10; reasons.append("15m near recent swing high")
    if float(a["upper_wick"]) >= max(float(a["body"])*1.15, price*0.0008):
        s15 += 10; reasons.append("15m upper-wick rejection")
    if float(a["close_position"]) <= 0.40:
        s15 += 8; reasons.append("15m close in lower candle range")
    if float(a["close"]) < float(a["open"]):
        s15 += 5; reasons.append("15m bearish candle")
    if float(a["rsi"]) < float(prev15["rsi"]) and float(a["rsi"]) >= 48:
        s15 += 7; reasons.append("15m RSI rolling over")
    if float(a["ema9"]) < float(a["ema21"]) or (float(a["close"]) < float(a["ema9"]) and float(prev15["close"]) >= float(prev15["ema9"])):
        s15 += 6; reasons.append("15m EMA/momentum weakening")
    if pd.notna(a["volume_ratio"]) and float(a["volume_ratio"]) >= 1.25:
        s15 += 4; reasons.append("15m volume expansion")

    # 4h: top proximity plus weakening momentum/rejection; no bearish trend required.
    if gap4 <= 2.5 or float(b["high"]) >= high4*0.997:
        s4 += 12; reasons.append("4h near recent swing high")
    if float(b["upper_wick"]) >= max(float(b["body"])*1.0, float(b["close"])*0.0012):
        s4 += 10; reasons.append("4h upper-wick rejection")
    if float(b["rsi"]) < float(prev4["rsi"]):
        s4 += 8; reasons.append("4h RSI turning down")
    if float(b["close"]) < float(b["ema9"]) or float(b["ema9"]) < float(b["ema21"]):
        s4 += 8; reasons.append("4h momentum weakening")
    if float(b["close"]) < float(b["open"]):
        s4 += 5; reasons.append("4h bearish candle")

    total=min(100,s15+s4)
    # Confirm only after a 15m close has broken the recent micro swing low.
    micro_low=float(d15.iloc[-5:-1]["low"].min())
    confirmed=bool(float(a["close"]) < micro_low and float(a["close"]) < float(a["ema9"]) and s4 >= 18)
    trigger=float(a["low"])*0.9995
    entry=trigger
    stop=float(a["high"])*1.001
    # Keep risk bounded; oversized signal candles are watch-only.
    risk=(stop/entry-1)*100 if entry>0 else 999
    target=entry*(1-TARGET_PCT/100)
    rr=TARGET_PCT/risk if risk>0 else 0

    if total >= 82 and confirmed and risk <= STOP_PCT and rr >= 1.5:
        grade="A+"; status="15m ROLLOVER CONFIRMED — WAIT FOR SIGNAL-LOW BREAK"
    elif total >= 72 and confirmed and risk <= STOP_PCT and rr >= 1.5:
        grade="A"; status="15m ROLLOVER CONFIRMED — WAIT FOR SIGNAL-LOW BREAK"
    elif total >= 58:
        grade="B"; status="TOPPING WATCH — WAIT FOR 15m LOW BREAK"
    else:
        grade="—"; status="NO TOPPING SETUP"
    return {"grade":grade,"score":total,"status":status,"entry":entry,
            "stop":stop,"target":target,"trigger":trigger,"price":price,
            "s15":s15,"s4":s4,"risk":risk,"rr":rr,
            "resistance_4h":high4,"gap_4h":gap4,"reasons":"; ".join(reasons)}


# ============================================================
# SPIKE HUNTER — 24H PUMP + PEAK / EXHAUSTION DETECTOR
# ============================================================

def evaluate_spike_setup(raw_15m, raw_4h):
    """Detect a 10%+ 24h rally and rank signs of a possible peak.

    20%+ rallies receive priority. A large gain alone is never a short signal:
    the score requires evidence of exhaustion/rollover, and 5m confirmation is
    displayed separately as live entry-timing context.
    """
    out = {
        "detected": False, "grade": "—", "score": 0, "status": "NO SPIKE",
        "gain_24h": None, "range_gain_24h": None, "peak_pullback": None,
        "peak_price": None, "current_price": None, "trigger": None,
        "stop": None, "target": None, "risk": None, "rr": None,
        "reasons": ""
    }
    if raw_15m is None or raw_4h is None or len(raw_15m) < 100 or len(raw_4h) < 35:
        return out

    d15 = add_indicators(raw_15m).reset_index(drop=True)
    d4 = add_indicators(raw_4h).reset_index(drop=True)
    # Use 96 completed 15m candles (approximately 24h); compare close to close.
    window = d15.iloc[-97:]
    start_close = float(window.iloc[0]["close"])
    current = d15.iloc[-1]
    price = float(current["close"])
    if start_close <= 0 or price <= 0:
        return out
    gain = (price / start_close - 1.0) * 100.0
    low_24h = float(window["low"].min())
    high_24h = float(window["high"].max())
    range_gain = (high_24h / low_24h - 1.0) * 100.0 if low_24h > 0 else 0.0
    # The close-to-close gain is the primary detector; low-to-high catches a
    # strong intraday pump that has already started retracing.
    qualifying_gain = max(gain, range_gain)
    if qualifying_gain < 10.0:
        return out

    out.update(detected=True, gain_24h=round(gain, 2),
               range_gain_24h=round(range_gain, 2), peak_price=high_24h,
               current_price=price,
               peak_pullback=round((high_24h / price - 1.0) * 100.0, 2))

    prev15 = d15.iloc[-2]
    prev4 = d4.iloc[-2]
    latest4 = d4.iloc[-1]
    score = 0
    reasons = []
    # 15m exhaustion / reversal evidence.
    body = float(current["body"])
    upper = float(current["upper_wick"])
    if upper >= max(body * 1.2, price * 0.0008):
        score += 12; reasons.append("15m upper-wick rejection")
    if float(current["close_position"]) <= 0.40:
        score += 10; reasons.append("15m close in lower candle range")
    if price < float(current["open"]):
        score += 7; reasons.append("15m bearish candle")
    if float(current["rsi"]) >= 68:
        score += 6; reasons.append("15m RSI overbought")
    if float(current["rsi"]) < float(prev15["rsi"]):
        score += 8; reasons.append("15m RSI turning down")
    if price < float(current["ema9"]) or float(current["ema9"]) < float(current["ema21"]):
        score += 9; reasons.append("15m EMA/momentum weakening")
    if pd.notna(current.get("volume_ratio")) and float(current["volume_ratio"]) >= 1.5 and price < float(current["open"]):
        score += 8; reasons.append("high-volume bearish response")

    # 4h context: prioritize a rally stalling near its recent high.
    high4 = float(d4.iloc[-25:-1]["high"].max())
    gap4 = max(0.0, (high4 / float(latest4["close"]) - 1.0) * 100.0)
    if float(latest4["high"]) >= high4 * 0.997 or gap4 <= 2.0:
        score += 10; reasons.append("4h near recent swing high")
    if float(latest4["upper_wick"]) >= max(float(latest4["body"]), float(latest4["close"]) * 0.001):
        score += 10; reasons.append("4h upper-wick rejection")
    if float(latest4["rsi"]) < float(prev4["rsi"]):
        score += 8; reasons.append("4h RSI rolling over")
    if float(latest4["close"]) < float(latest4["ema9"]) or float(latest4["ema9"]) < float(latest4["ema21"]):
        score += 8; reasons.append("4h momentum weakening")

    # A meaningful pullback from the 24h high adds evidence, but isn't enough alone.
    pullback = (high_24h / price - 1.0) * 100.0
    if pullback >= 2.0:
        score += 8; reasons.append("price retreating from 24h peak")
    if pullback >= 4.0:
        score += 5; reasons.append("material peak retracement")

    # Entry trigger is the latest completed 15m candle low. 5m break/retest is
    # checked separately and never changes this rule-based grade.
    trigger = float(current["low"]) * 0.9995
    stop = max(high_24h, float(current["high"])) * 1.001
    risk = (stop / trigger - 1.0) * 100.0 if trigger > 0 else 999.0
    target = trigger * (1.0 - TARGET_PCT / 100.0)
    rr = TARGET_PCT / risk if risk > 0 else 0.0

    if score >= 78 and pullback >= 1.0 and risk <= STOP_PCT and rr >= 1.5:
        grade, status = "A+", "SPIKE PEAK ROLLOVER — 5m CONFIRMATION NEEDED"
    elif score >= 66 and pullback >= 0.75 and risk <= STOP_PCT and rr >= 1.5:
        grade, status = "A", "SPIKE EXHAUSTION — 5m CONFIRMATION NEEDED"
    elif score >= 45:
        grade, status = "B", "SPIKE WATCH — WAIT FOR REVERSAL"
    else:
        grade, status = "C", "SPIKE DETECTED — STILL TOO EARLY"

    band = "20%+ MAJOR SPIKE" if qualifying_gain >= 20.0 else "10–19.9% SPIKE"
    out.update(grade=grade, score=min(100, score), status=f"{band} | {status}",
               trigger=trigger, stop=stop, target=target, risk=risk, rr=rr,
               reasons="; ".join(reasons) if reasons else "No meaningful exhaustion evidence yet")
    return out

# ============================================================
# LIVE 5m RETEST / ENTRY-TIMING CHECK (NO HISTORICAL SIMULATION)
# ============================================================

def evaluate_live_5m_retest(raw_5m, level):
    """Check current completed 5m candles for break -> retest -> rejection.

    This is displayed as live confirmation/context only. It never changes the
    15m/4h grade and is not included in any historical simulation.
    """
    result = {
        "status": "5m DATA UNAVAILABLE", "detail": "Could not retrieve enough completed 5m candles",
        "retest_confirmed": False, "last_price": None
    }
    if raw_5m is None or raw_5m.empty or len(raw_5m) < 30 or level is None:
        return result
    try:
        level = float(level)
        if level <= 0:
            return result
        data = add_indicators(raw_5m).reset_index(drop=True)
        data = data.tail(48).reset_index(drop=True)
        last = data.iloc[-1]
        result["last_price"] = float(last["close"])

        # Locate the most recent completed 5m close below the trigger/support.
        broken = [i for i in range(max(0, len(data)-25), len(data)-1)
                  if float(data.iloc[i]["close"]) < level]
        if not broken:
            if float(last["close"]) < level:
                result.update(status="5m BREAK BELOW LEVEL", detail="Price is below the level; waiting for a retest/rejection candle")
            else:
                result.update(status="NO FRESH 5m BREAK", detail="No recent completed 5m close below the trigger/support")
            return result

        break_idx = broken[-1]
        after = data.iloc[break_idx+1:].reset_index(drop=True)
        if after.empty:
            result.update(status="5m BREAK — RETEST PENDING", detail="Break detected; waiting for price to retest the level")
            return result

        # Find the latest candle that trades back near the broken level.
        touched = []
        for i, candle in after.iterrows():
            high = float(candle["high"])
            close = float(candle["close"])
            if high >= level * (1 - 0.0035) and close <= level * (1 + 0.0035):
                touched.append(i)
        if not touched:
            result.update(status="5m BREAK — RETEST PENDING", detail="Break detected, but price has not retested within 0.35% of the level")
            return result

        touch_idx = touched[-1]
        rejection = after.iloc[touch_idx]
        bearish = float(rejection["close"]) < float(rejection["open"])
        below_level = float(rejection["close"]) <= level * (1 - 0.0005)
        ema_bearish = (pd.notna(rejection.get("ema9")) and pd.notna(rejection.get("ema21"))
                        and float(rejection["ema9"]) < float(rejection["ema21"])
                        and float(rejection["close"]) < float(rejection["ema9"]))
        volume_ok = pd.notna(rejection.get("volume_ratio")) and float(rejection["volume_ratio"]) >= 0.75
        if bearish and below_level and ema_bearish and volume_ok:
            result.update(status="5m RETEST CONFIRMED", detail="Break → retest → bearish rejection; 5m momentum and volume agree", retest_confirmed=True)
            return result

        if float(last["close"]) > level * (1 + 0.0035):
            result.update(status="5m LEVEL RECLAIMED", detail="Price closed more than 0.35% above the broken level; retest is invalidated")
        else:
            result.update(status="5m RETEST SEEN — NOT CONFIRMED", detail="Price retested the level, but bearish close / EMA / volume confirmation is incomplete")
        return result
    except Exception as exc:
        result.update(status="5m CHECK ERROR", detail=str(exc)[:140])
        return result


# ============================================================
# TOP HUNTER 3.6 — EXHAUSTION, REGIME, ENTRY, SPIKE 2.0, TRACKING
# ============================================================

def atr_percent(df, period=14):
    if df is None or len(df) < period + 2:
        return 0.0
    d = df.copy()
    prev = d["close"].shift(1)
    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - prev).abs(),
        (d["low"] - prev).abs()
    ], axis=1).max(axis=1)
    atr = float(tr.rolling(period).mean().iloc[-1])
    close = float(d["close"].iloc[-1])
    return (atr / close * 100.0) if close > 0 and np.isfinite(atr) else 0.0


def assess_exhaustion_36(raw_15m, raw_4h, downside):
    """Detect late breakdowns / shorts too close to support or after a sharp dump."""
    result = {"blocked": False, "score": 0, "warning": "No major exhaustion warning",
              "reasons": [], "room_pct": float((downside or {}).get("room_pct", 0.0))}
    if raw_15m is None or raw_4h is None or len(raw_15m) < 30 or len(raw_4h) < 25:
        result.update(blocked=True, warning="Insufficient data for exhaustion protection", reasons=["insufficient exhaustion history"])
        return result
    d15 = add_indicators(raw_15m).reset_index(drop=True)
    d4 = add_indicators(raw_4h).reset_index(drop=True)
    a, b = d15.iloc[-1], d4.iloc[-1]
    reasons, score = [], 0
    room = float((downside or {}).get("room_pct", 0.0))
    if (downside or {}).get("bottom_warning"):
        score += 35; reasons.append("existing 4h bottom/support warning")
    if room < 1.5:
        score += 30; reasons.append("less than 1.5% room to 4h support")
    elif room < 3.0:
        score += 15; reasons.append("limited room to 4h support")
    if float(b["rsi"]) < 30:
        score += 20; reasons.append("4h RSI deeply oversold")
    elif float(b["rsi"]) < 35:
        score += 10; reasons.append("4h RSI oversold")
    if len(d15) > EXHAUSTION_15M_LOOKBACK:
        old = float(d15.iloc[-(EXHAUSTION_15M_LOOKBACK+1)]["close"])
        dump = (float(a["close"]) / old - 1) * 100 if old > 0 else 0
        if dump <= -5.0:
            score += 25; reasons.append(f"15m market already dropped {abs(dump):.1f}% over 2h")
        elif dump <= -3.0:
            score += 12; reasons.append(f"15m market extended down {abs(dump):.1f}% over 2h")
    if float(a["rsi"]) < 28:
        score += 15; reasons.append("15m RSI deeply oversold")
    if float(a["lower_wick"]) > max(float(a["body"]) * 1.4, float(a["close"]) * 0.001):
        score += 10; reasons.append("15m lower-wick rejection suggests dip buying")
    blocked = score >= 45
    result.update(blocked=blocked, score=min(100, score),
                  warning="SHORT BLOCK — EXHAUSTION / BOTTOM RISK" if blocked else ("CAUTION — LATE / EXTENDED MOVE" if score >= 25 else "No major exhaustion warning"),
                  reasons=reasons)
    return result


@st.cache_data(ttl=240)
def get_market_regime():
    """BTC/ETH are context gauges only; they are never added to the short universe."""
    states = []
    for symbol in ["BTC-USDT-SWAP", "ETH-USDT-SWAP"]:
        try:
            h1 = get_candles(symbol, "1H", limit=100)
            h4 = get_candles(symbol, "4H", limit=100)
            s1, s4 = get_timeframe_state(h1), get_timeframe_state(h4)
            if s1 and s4 and len(h4) >= 8:
                move4 = (float(h4.iloc[-1]["close"]) / float(h4.iloc[-7]["close"]) - 1) * 100
                states.append({"symbol": symbol, "bearish": s1["bearish"] and s4["bearish"],
                               "weak": s1["weak"] or s4["weak"], "move4": move4})
        except Exception:
            continue
    if not states:
        return {"regime": "UNKNOWN", "score_adjustment": 0, "detail": "BTC/ETH context unavailable"}
    bearish = sum(x["bearish"] for x in states)
    weak = sum(x["weak"] for x in states)
    avg_move = float(np.mean([x["move4"] for x in states]))
    if bearish == len(states) and avg_move <= -6:
        regime, adj = "EXTREME SELL-OFF", -8
    elif bearish == len(states):
        regime, adj = "BEARISH", 8
    elif weak >= 1:
        regime, adj = "MIXED / SIDEWAYS", 0
    else:
        regime, adj = "BULLISH RISK-ON", -12
    return {"regime": regime, "score_adjustment": adj,
            "detail": f"BTC/ETH 6x4h average move {avg_move:+.2f}% | {bearish}/2 bearish"}


def build_entry_plan_36(price, level, atr_pct_value, direction="short"):
    """Estimate a structure-based pullback entry and explicitly flag chasing."""
    if price is None or level is None or float(price) <= 0 or float(level) <= 0:
        return {"entry_low": None, "entry_high": None, "ideal": None, "distance": None, "state": "NO ENTRY PLAN"}
    level, price = float(level), float(price)
    band = min(0.55, max(0.18, float(atr_pct_value) * 0.18 if atr_pct_value else 0.25))
    low, high = level * (1 - band / 100), level * (1 + band / 100)
    ideal = level * (1 + min(0.12, band * 0.25) / 100)
    distance = (price / ideal - 1) * 100
    if price < low * (1 - MAX_CHASE_DISTANCE_PCT / 100):
        state = "MISSED / DO NOT CHASE"
    elif price < low:
        state = "WAIT FOR PULLBACK"
    elif price <= high:
        state = "IN ENTRY ZONE"
    elif price <= high * 1.003:
        state = "RETEST ZONE TESTING"
    else:
        state = "WAIT — PRICE ABOVE ZONE"
    return {"entry_low": low, "entry_high": high, "ideal": ideal,
            "distance": distance, "state": state, "band_pct": band}


def enhance_spike_peak_36(raw_15m, spike):
    """Add blow-off volume, failed-high, VWAP stretch and RSI-divergence evidence."""
    if not spike.get("detected") or raw_15m is None or len(raw_15m) < 100:
        return spike
    d = add_indicators(raw_15m).reset_index(drop=True)
    w = d.tail(96).reset_index(drop=True)
    last = w.iloc[-1]
    score = int(spike.get("score", 0))
    reasons = [x for x in str(spike.get("reasons", "")).split("; ") if x]
    vol = float(last["volume_ratio"]) if pd.notna(last["volume_ratio"]) else 0
    if vol >= 2.5 and float(last["close_position"]) < 0.45:
        score += 12; reasons.append("climactic volume with weak close")
    elif vol >= 2.0:
        score += 6; reasons.append("2x+ volume expansion near peak")
    # Compare price highs and RSI at two recent sub-windows for bearish divergence.
    left, right = w.iloc[-48:-24], w.iloc[-24:]
    if len(left) and len(right):
        left_high = left.loc[left["high"].idxmax()]
        right_high = right.loc[right["high"].idxmax()]
        if float(right_high["high"]) > float(left_high["high"]) and float(right_high["rsi"]) < float(left_high["rsi"]) - 3:
            score += 12; reasons.append("15m bearish RSI divergence at a higher high")
    # Volume-weighted average price of the recent 24h window.
    volume_sum = float(w["volume"].sum())
    if volume_sum > 0:
        vwap = float((w["close"] * w["volume"]).sum() / volume_sum)
        vwap_gap = (float(last["close"]) / vwap - 1) * 100 if vwap > 0 else 0
        if vwap_gap <= -1.0:
            score += 8; reasons.append("price lost 24h volume-weighted average")
        spike["vwap_24h"] = vwap
        spike["vwap_gap_pct"] = vwap_gap
    # Failed high: price made a fresh 24h high but closed materially below it.
    high_24 = float(w["high"].max())
    if float(last["high"]) >= high_24 * 0.999 and float(last["close"]) < float(last["high"]) * 0.985:
        score += 10; reasons.append("fresh 24h high failed to hold")
    score = min(100, score)
    pullback = float(spike.get("peak_pullback") or 0)
    risk = float(spike.get("risk") or 999)
    rr = float(spike.get("rr") or 0)
    if score >= 88 and pullback >= 1.0 and risk <= STOP_PCT and rr >= 1.5:
        grade = "A+"
    elif score >= 72 and pullback >= 0.75 and risk <= STOP_PCT and rr >= 1.5:
        grade = "A"
    elif score >= 48:
        grade = "B"
    else:
        grade = "C"
    spike.update(score=score, grade=grade, reasons="; ".join(reasons))
    return spike


def _safe_read_csv(path):
    try:
        return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def update_paper_log(signals, current_prices, current_candles, current_history):
    """Append each unique 15m signal once and resolve pending outcomes stop-first."""
    df = _safe_read_csv(SIGNAL_LOG_FILE)
    if df.empty:
        df = pd.DataFrame(columns=["signal_id", "created_utc", "signal_bar_ts", "pair", "engine", "grade", "regime", "signal_price", "entry_low", "entry_high", "ideal_entry", "stop", "target", "5m_status", "paper_status", "paper_pnl_pct", "resolved_utc", "actual_status", "actual_pnl_pct", "notes"])
    # Ensure text/status columns can safely receive strings after pandas reads an
    # existing CSV and infers an overly narrow dtype (for example all-empty dates).
    text_columns = ["signal_id", "created_utc", "pair", "engine", "grade", "regime",
                    "5m_status", "paper_status", "resolved_utc", "actual_status", "notes"]
    for column in text_columns:
        if column not in df.columns:
            df[column] = ""
        df[column] = df[column].astype("object")
    # Replay completed 15m candles since each signal, so skipped scans do not lose outcomes.
    now = datetime.now(timezone.utc).isoformat()
    for idx, row in df.iterrows():
        status = str(row.get("paper_status", ""))
        if status not in ["WAITING ENTRY", "OPEN"]:
            continue
        key = str(row.get("pair", ""))
        px = current_prices.get(key)
        hist = current_history.get(key)
        if px is None or pd.isna(px) or hist is None or hist.empty:
            continue
        entry = pd.to_numeric(row.get("ideal_entry"), errors="coerce")
        entry_low = pd.to_numeric(row.get("entry_low"), errors="coerce")
        entry_high = pd.to_numeric(row.get("entry_high"), errors="coerce")
        stop = pd.to_numeric(row.get("stop"), errors="coerce")
        target = pd.to_numeric(row.get("target"), errors="coerce")
        signal_ts = pd.to_numeric(row.get("signal_bar_ts"), errors="coerce")
        if pd.isna(entry) or entry <= 0:
            continue
        if pd.isna(signal_ts):
            signal_ts = -1
        candles_after = hist[hist["timestamp"] > float(signal_ts)].sort_values("timestamp")
        for _, candle in candles_after.iterrows():
            high, low = float(candle["high"]), float(candle["low"])
            if status == "WAITING ENTRY":
                zone_touched = (not pd.isna(entry_low) and not pd.isna(entry_high)
                                and high >= float(entry_low) and low <= float(entry_high))
                if not zone_touched:
                    continue
                status = "OPEN"
                df.at[idx, "paper_status"] = status
            # Conservative same-candle ordering: stop wins if stop and target are both touched.
            if not pd.isna(stop) and high >= float(stop):
                status = "STOP"
                df.at[idx, "paper_status"] = status
                df.at[idx, "paper_pnl_pct"] = -((float(stop) / float(entry) - 1) * 100)
                df.at[idx, "resolved_utc"] = now
                break
            if not pd.isna(target) and low <= float(target):
                status = "TARGET"
                df.at[idx, "paper_status"] = status
                df.at[idx, "paper_pnl_pct"] = (float(entry) - float(target)) / float(entry) * 100
                df.at[idx, "resolved_utc"] = now
                break
        if status == "OPEN":
            df.at[idx, "paper_pnl_pct"] = (float(entry) - float(px)) / float(entry) * 100

    known = set(df["signal_id"].astype(str)) if "signal_id" in df else set()
    new_rows = []
    for sig in signals:
        bar_ts = str(sig.get("bar_timestamp", ""))
        raw = f"{sig['pair']}|{sig['engine']}|{bar_ts}"
        sid = hashlib.sha1(raw.encode()).hexdigest()[:16]
        if sid in known:
            continue
        new_rows.append({"signal_id": sid, "created_utc": now, "signal_bar_ts": sig.get("bar_timestamp"), "pair": sig["pair"], "engine": sig["engine"],
                         "grade": sig.get("grade"), "regime": sig.get("regime"), "signal_price": sig.get("price"),
                         "entry_low": sig.get("entry_low"), "entry_high": sig.get("entry_high"), "ideal_entry": sig.get("entry"),
                         "stop": sig.get("stop"), "target": sig.get("target"), "5m_status": sig.get("five"),
                         "paper_status": "WAITING ENTRY", "paper_pnl_pct": np.nan, "resolved_utc": "",
                         "actual_status": "NOT LOGGED", "actual_pnl_pct": np.nan, "notes": ""})
    if new_rows:
        df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    df.to_csv(SIGNAL_LOG_FILE, index=False)
    return df, len(new_rows)


def walk_forward_baseline(data, symbol, cost_pct, folds=3):
    """Chronological expanding-window OOS checks of the original 15m baseline."""
    rows = []
    n = len(data)
    if n < 500:
        return rows
    # Validation blocks start after 40%, 55%, and 70% of history; no random shuffle.
    starts = [int(n * x) for x in (0.40, 0.55, 0.70)]
    ends = [int(n * x) for x in (0.55, 0.70, 0.90)]
    for fold, (start, end) in enumerate(zip(starts[:folds], ends[:folds]), 1):
        trades = collect_segment_trades(data, symbol, start, end)
        summary = summarize_trades(trades, cost_pct)
        if summary:
            rows.append({"Pair": symbol, "Fold": fold, "OOS Start": str(pd.to_datetime(data.iloc[start]["timestamp"], unit="ms", utc=True)),
                         "OOS End": str(pd.to_datetime(data.iloc[min(end, n-1)]["timestamp"], unit="ms", utc=True)),
                         "Trades": summary["trades"], "Target %": summary["target_rate"], "Stop %": summary["stop_rate"],
                         "Avg Adverse %": summary["adverse"], "Net Avg %": summary["net_average"]})
    return rows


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

st.sidebar.header("Top Hunter 3.6 settings")
walk_forward_enabled = st.sidebar.checkbox("Run 3-fold walk-forward baseline validation", value=True)
historical_limit = st.sidebar.slider("Pairs for historical analysis", 10, 40, HISTORICAL_MARKET_LIMIT, 5)
cost_pct = st.sidebar.number_input("Estimated round-trip cost (%)", min_value=0.0, max_value=1.0, value=0.10, step=0.01, format="%.2f")
st.sidebar.caption("Estimated cost only. Actual BTCC fees, funding, slippage and execution costs may differ.")
st.sidebar.write("**Timeframe roles**")
st.sidebar.write("4h: swing-high context, topping/exhaustion and breakdown support room")
st.sidebar.write("1h: trend confirmation for breakdown grades")
st.sidebar.write("15m: breakdowns + topping/rollover trigger")
st.sidebar.write("5m: live break/retest/rejection check for candidates only")
st.sidebar.write("BTC/ETH: market-regime context only; never scanned as trade candidates")
st.sidebar.write("Paper signal log: local CSV, separate from actual trade records")
st.sidebar.write("**Trade parameters**")
st.sidebar.write(f"Target: {TARGET_PCT:.1f}% | Maximum stop: {STOP_PCT:.1f}%")
st.sidebar.write("**Entry discipline**")
st.sidebar.write("A/A+ breakdowns require bearish 1h + 4h, clear downside room and volume/close quality. Topping A/A+ require a 15m rollover trigger plus 4h topping context. The 5m retest is displayed as extra live confirmation, not a grade gate.")
st.sidebar.write("B = watch only. Grades are rule-based scores, not win probabilities.")
run_scan = st.button("🚀 Run Top Hunter 3.6", type="primary", use_container_width=True)


# ============================================================
# MAIN SCAN
# ============================================================

if run_scan:
    try:
        with st.spinner("Matching BTCC pairs to live OKX contracts..."):
            markets, unavailable = get_matched_markets()
        regime = get_market_regime()
        if not markets:
            st.error("No matched BTCC contracts are currently available.")
            st.stop()
        st.info(f"{len(markets)} matched contracts are available on OKX. Regime: {regime['regime']} — {regime['detail']}. Scanning 15m, 1h and 4h; 5m is fetched only for candidates.")
        progress=st.progress(0); status=st.empty()
        breakdown_setups=[]; topping_setups=[]; spike_setups=[]; scan_errors=[]; market_history=[]; live_5m_data_cache={}
        training_trades=[]; validation_trades=[]; walk_forward_rows=[]; scanned_count=0; paper_signals=[]; current_prices={}; current_candles={}; current_history={}
        historical_symbols={item["symbol"] for item in markets[:historical_limit]}

        for number, market in enumerate(markets):
            symbol=market["symbol"]
            status.write(f"Checking {symbol} ({number+1}/{len(markets)})")
            try:
                raw_15m=get_candles(symbol,"15m",limit=300)
                raw_1h=get_candles(symbol,"1H",limit=120)
                raw_4h=get_candles(symbol,"4H",limit=120)
                if len(raw_15m)<60 or len(raw_1h)<55 or len(raw_4h)<55:
                    scan_errors.append(f"{symbol}: insufficient timeframe history")
                    continue
                data_15m=add_indicators(raw_15m)
                state_1h=get_timeframe_state(raw_1h)
                state_4h=get_timeframe_state(raw_4h)
                downside=assess_4h_downside_room(raw_4h)
                exhaustion=assess_exhaustion_36(raw_15m,raw_4h,downside)
                atr15=atr_percent(raw_15m)
                if state_1h is None or state_4h is None:
                    scan_errors.append(f"{symbol}: timeframe indicators unavailable")
                    continue
                latest=data_15m.iloc[-1]
                required=["previous_high","previous_low","resistance_gap","rsi","ema9","ema21","volume_ratio","close_position"]
                if any(pd.isna(latest.get(k)) for k in required):
                    continue
                scanned_count+=1
                current_prices[symbol]=float(latest["close"])
                current_candles[symbol]={"high":float(latest["high"]),"low":float(latest["low"]),"timestamp":int(latest["timestamp"])}
                current_history[symbol]=raw_15m.tail(300).copy()

                if symbol in historical_symbols:
                    historical_15m=get_candles(symbol,"15m",limit=300,history_pages=4)
                    if len(historical_15m)>=400:
                        historical_15m=add_indicators(historical_15m)
                        split=int(len(historical_15m)*TRAINING_SPLIT)
                        training_trades.extend(collect_segment_trades(historical_15m,symbol,25,split))
                        validation_trades.extend(collect_segment_trades(historical_15m,symbol,split,len(historical_15m)))
                        if walk_forward_enabled:
                            walk_forward_rows.extend(walk_forward_baseline(historical_15m,symbol,cost_pct,folds=3))

                if find_breakdown(latest):
                    trade=calculate_breakdown_trade(latest,atr15)
                    if trade:
                        if symbol not in live_5m_data_cache:
                            live_5m_data_cache[symbol]=get_candles(symbol,"5m",limit=120)
                        five=evaluate_live_5m_retest(live_5m_data_cache[symbol],trade["support"])
                        grade=classify_breakdown(latest,state_1h,state_4h,downside)
                        confidence=confidence_score(latest,state_1h,state_4h,downside)
                        confidence=max(0,min(100,confidence+regime["score_adjustment"]))
                        if exhaustion["blocked"] or trade["chased"] or trade["reclaimed"]:
                            grade="B"
                        eligible=(grade in ["A","A+"] and not exhaustion["blocked"] and not trade["chased"] and not trade["reclaimed"] and not downside["bottom_warning"] and downside["room_pct"]>=A_MIN_DOWNSIDE_ROOM and trade["risk_reward"]>=1.5)
                        if grade in ["A","A+"] and not eligible: grade="B"
                        confirmation="A+ CONFIRMED" if grade=="A+" and five["retest_confirmed"] else "A+ EARLY — WATCH ONLY" if grade=="A+" else "A CONFIRMED" if grade=="A" and five["retest_confirmed"] else "WAIT FOR 5m CONFIRMATION" if grade in ["A","A+"] else "MONITOR ONLY"
                        entry_plan=build_entry_plan_36(trade["current"],trade["support"],atr15)
                        breakdown_setups.append({
                            "Pair":symbol,"Grade":grade,"Signal State":confirmation,"Eligible":"YES" if eligible and five["retest_confirmed"] else "NO","Setup":"BREAKDOWN",
                            "Status":trade["status"],"Entry Timing":entry_plan["state"],"Confidence Score":confidence,"Current Price":trade["current"],
                            "Broken Support":trade["support"],"Entry Zone Low":trade["entry_low"],"Entry Zone High":trade["entry_high"],
                            "Ideal Entry":trade["entry"],"Stop":trade["stop"],"Target":trade["target"],"Risk %":trade["risk_pct"],
                            "Reward %":trade["reward_pct"],"Risk/Reward":trade["risk_reward"],"Distance to Entry %":trade["distance"],
                            "4h Support":downside["support"],"Downside Room %":round(downside["room_pct"],2),"4h Bottom Warning":downside["warning"],
                            "Exhaustion Score":exhaustion["score"],"Exhaustion Warning":exhaustion["warning"],"Market Regime":regime["regime"],
                            "4h Trend":"BEARISH" if state_4h["bearish"] else "WEAK" if state_4h["weak"] else "BULLISH",
                            "1h Trend":"BEARISH" if state_1h["bearish"] else "WEAK" if state_1h["weak"] else "BULLISH",
                            "15m RSI":float(latest["rsi"]),"15m Volume Ratio":float(latest["volume_ratio"]),
                            "15m Close Position":close_position_value(latest),"5m Retest":five["status"],"5m Detail":five["detail"],"24h OKX Volume":market["volume"]})
                        paper_signals.append({"pair":symbol,"engine":"BREAKDOWN","grade":grade,"regime":regime["regime"],"price":trade["current"],"entry_low":trade["entry_low"],"entry_high":trade["entry_high"],"entry":trade["entry"],"stop":trade["stop"],"target":trade["target"],"five":five["status"],"bar_timestamp":int(raw_15m.iloc[-1]["timestamp"])})

                top=evaluate_topping_setup(raw_15m,raw_4h)
                if top["grade"] in ["A+","A","B"]:
                    if symbol not in live_5m_data_cache:
                        live_5m_data_cache[symbol]=get_candles(symbol,"5m",limit=120)
                    five=evaluate_live_5m_retest(live_5m_data_cache[symbol],top["trigger"])
                    top_entry=build_entry_plan_36(top["price"],top["trigger"],atr15)
                    top_score_adjusted=max(0,min(100,int(top["score"]+regime["score_adjustment"])))
                    top_grade=top["grade"]
                    if regime["regime"]=="BULLISH RISK-ON" and top_grade in ["A","A+"] and top_score_adjusted < 72: top_grade="B"
                    if exhaustion["blocked"] or top_entry["state"]=="MISSED / DO NOT CHASE": top_grade="B"
                    top_state="A+ CONFIRMED" if top_grade=="A+" and five["retest_confirmed"] else "A+ EARLY — WATCH ONLY" if top_grade=="A+" else "A CONFIRMED" if top_grade=="A" and five["retest_confirmed"] else "WAIT FOR 5m CONFIRMATION" if top_grade in ["A","A+"] else "MONITOR ONLY"
                    topping_setups.append({"Pair":symbol,"Grade":top_grade,"Signal State":top_state,"Score":top_score_adjusted,"Raw Score":top["score"],"Status":top["status"],"Entry Timing":top_entry["state"],"Entry Zone Low":top_entry["entry_low"],"Entry Zone High":top_entry["entry_high"],"5m Retest":five["status"],"5m Detail":five["detail"],
                        "Current Price":top["price"],"Entry Trigger":top["trigger"],"Ideal Entry":top_entry["ideal"],"Stop":top["stop"],
                        "Target":top["target"],"Risk %":top.get("risk"),"Risk/Reward":top.get("rr"),"15m Score":top["s15"],
                        "4h Score":top["s4"],"4h Resistance":top.get("resistance_4h"),"Distance to 4h High %":top.get("gap_4h"),
                        "Exhaustion Score":exhaustion["score"],"Exhaustion Warning":exhaustion["warning"],"Market Regime":regime["regime"],
                        "Reasons":top["reasons"],"24h OKX Volume":market["volume"]})
                    paper_signals.append({"pair":symbol,"engine":"TOPPING","grade":top_grade,"regime":regime["regime"],"price":top["price"],"entry_low":top_entry["entry_low"],"entry_high":top_entry["entry_high"],"entry":top_entry["ideal"],"stop":top["stop"],"target":top["target"],"five":five["status"],"bar_timestamp":int(raw_15m.iloc[-1]["timestamp"])})

                spike=enhance_spike_peak_36(raw_15m,evaluate_spike_setup(raw_15m,raw_4h))
                if spike["detected"]:
                    if symbol not in live_5m_data_cache:
                        live_5m_data_cache[symbol]=get_candles(symbol,"5m",limit=120)
                    five=evaluate_live_5m_retest(live_5m_data_cache[symbol],spike["trigger"])
                    spike_score_adjusted=max(0,min(100,int(spike["score"]+regime["score_adjustment"])))
                    spike_grade=spike["grade"]
                    if regime["regime"]=="BULLISH RISK-ON" and spike_grade in ["A","A+"] and spike_score_adjusted < 72: spike_grade="B"
                    if exhaustion["blocked"]: spike_grade="B" if spike_grade in ["A","A+"] else spike_grade
                    spike_entry=build_entry_plan_36(spike["current_price"],spike["trigger"],atr15)
                    spike_state="A+ CONFIRMED" if spike_grade=="A+" and five["retest_confirmed"] else "A+ EARLY — WATCH ONLY" if spike_grade=="A+" else "A CONFIRMED" if spike_grade=="A" and five["retest_confirmed"] else "WAIT FOR 5m CONFIRMATION" if spike_grade in ["A","A+"] else "MONITOR ONLY"
                    spike_setups.append({
                        "Pair":symbol,"Spike Tier":"20%+" if max(spike["gain_24h"],spike["range_gain_24h"])>=20 else "10–19.9%",
                        "Grade":spike_grade,"Signal State":spike_state,"Score":spike_score_adjusted,"Raw Score":spike["score"],"Status":spike["status"],"Entry Timing":spike_entry["state"],
                        "Entry Zone Low":spike_entry["entry_low"],"Entry Zone High":spike_entry["entry_high"],
                        "24h Close Change %":spike["gain_24h"],"24h Low-to-High %":spike["range_gain_24h"],
                        "Peak Pullback %":spike["peak_pullback"],"Peak Price":spike["peak_price"],
                        "Current Price":spike["current_price"],"Entry Trigger":spike["trigger"],"Ideal Entry":spike_entry["ideal"],
                        "Stop":spike["stop"],"Target":spike["target"],"Risk %":spike["risk"],
                        "Risk/Reward":spike["rr"],"5m Retest":five["status"],"5m Detail":five["detail"],
                        "Exhaustion Score":exhaustion["score"],"Exhaustion Warning":exhaustion["warning"],"Market Regime":regime["regime"],
                        "24h VWAP":spike.get("vwap_24h"),"VWAP Gap %":spike.get("vwap_gap_pct"),"Reasons":spike["reasons"],"24h OKX Volume":market["volume"]
                    })
                    paper_signals.append({"pair":symbol,"engine":"SPIKE","grade":spike_grade,"regime":regime["regime"],"price":spike["current_price"],"entry_low":spike_entry["entry_low"],"entry_high":spike_entry["entry_high"],"entry":spike_entry["ideal"],"stop":spike["stop"],"target":spike["target"],"five":five["status"],"bar_timestamp":int(raw_15m.iloc[-1]["timestamp"])})

                if symbol in historical_symbols and is_early_signal(latest) and training_trades:
                    current=feature_record(latest,symbol)
                    match=historical_match(current,training_trades)
                    if match:
                        current.update(match); market_history.append(current)
            except Exception as error:
                scan_errors.append(f"{symbol}: {str(error)[:120]}")
            progress.progress((number+1)/len(markets)); time.sleep(0.05)

        progress.progress(1.0); status.success("Top Hunter 3.6 scan complete.")
        paper_df, new_paper_count = update_paper_log(paper_signals,current_prices,current_candles,current_history)
        st.success(f"Paper tracker updated: {new_paper_count} new unique signals logged. {len(paper_df)} total signals retained locally.")
        st.subheader("🌐 Market regime filter")
        regime_cols=st.columns(3)
        regime_cols[0].metric("BTC / ETH regime",regime["regime"])
        regime_cols[1].metric("Ranking adjustment",f"{regime['score_adjustment']:+d}")
        regime_cols[2].metric("Exhaustion-blocked candidates",sum(bool(x.get("Exhaustion Warning","").startswith("SHORT BLOCK")) for x in breakdown_setups+topping_setups+spike_setups))
        st.caption(regime["detail"] + ". BTC and ETH are context gauges only, not trade candidates.")
        st.subheader("BTCC pair coverage")
        cols=st.columns(4); cols[0].metric("BTCC pairs supplied",len(BTCC_CONTRACTS)); cols[1].metric("Live OKX matches",len(markets)); cols[2].metric("Successfully scanned",scanned_count); cols[3].metric("Unavailable / issues",len(unavailable)+len(scan_errors))
        if unavailable:
            with st.expander(f"BTCC pairs without a live OKX match ({len(unavailable)})"): st.write(", ".join(unavailable))
        if scan_errors:
            with st.expander(f"Pairs with scanning issues ({len(scan_errors)})"):
                for issue in scan_errors: st.write(issue)

        st.subheader("🎯 15m breakdown opportunities + live 5m retest check")
        if breakdown_setups:
            df=pd.DataFrame(breakdown_setups); order={"A+":0,"A":1,"B":2,"C":3}
            df["_order"]=df["Grade"].map(order).fillna(5); df=df.sort_values(["_order","Confidence Score"],ascending=[True,False]).drop(columns=["_order"])
            show=df.copy()
            for c in ["Current Price","Broken Support","Entry Zone Low","Entry Zone High","Ideal Entry","Stop","Target"]: show[c]=show[c].map(lambda x:f"{x:.8g}" if pd.notna(x) else "N/A")
            st.dataframe(show,use_container_width=True,hide_index=True)
            st.download_button("Download breakdown setups CSV",df.to_csv(index=False),file_name="top_hunter_36_breakdowns.csv",mime="text/csv")
            cols=st.columns(4); cols[0].metric("A+ setups",sum(x["Grade"]=="A+" for x in breakdown_setups)); cols[1].metric("A setups",sum(x["Grade"]=="A" for x in breakdown_setups)); cols[2].metric("B / monitor",sum(x["Grade"]=="B" for x in breakdown_setups)); cols[3].metric("Eligible",sum(x["Eligible"]=="YES" for x in breakdown_setups))
            st.markdown("#### Breakdown setup details")
            for item in df.head(20).to_dict("records"):
                with st.expander(f"{item['Grade']} — {item['Pair']} — {item['Status']} — {'ELIGIBLE' if item['Eligible']=='YES' else 'MONITOR'}"):
                    cols=st.columns(4)
                    cols[0].metric("Current price",f"{item['Current Price']:.8g}")
                    cols[1].metric("Broken support",f"{item['Broken Support']:.8g}")
                    cols[2].metric("Ideal entry",f"{item['Ideal Entry']:.8g}")
                    cols[3].metric("Confidence",f"{item['Confidence Score']:.1f}/100")
                    cols=st.columns(4)
                    cols[0].metric("Stop",f"{item['Stop']:.8g}")
                    cols[1].metric("Target",f"{item['Target']:.8g}")
                    cols[2].metric("Risk/reward",f"{item['Risk/Reward']:.2f}:1")
                    cols[3].metric("Downside room",f"{item['Downside Room %']:.2f}%")
                    st.write(f"**Entry zone:** {item['Entry Zone Low']:.8g} – {item['Entry Zone High']:.8g} | **Distance to entry:** {item['Distance to Entry %']:.2f}%")
                    st.write(f"**Trend context:** 1h {item['1h Trend']} | 4h {item['4h Trend']} | **4h support:** {item['4h Support']:.8g}")
                    st.write(f"**15m conditions:** RSI {item['15m RSI']:.1f} | volume ratio {item['15m Volume Ratio']:.2f}x | close position {item['15m Close Position']:.2f}")
                    st.write(f"**4h bottom warning:** {item['4h Bottom Warning']}")
                    st.write(f"**5m live retest:** {item['5m Retest']} — {item['5m Detail']}")
        else: st.info("No 15m breakdown setups met the current rules.")

        st.subheader("🏔️ 15m + 4h topping / rollover opportunities + live 5m retest check")
        if topping_setups:
            topdf=pd.DataFrame(topping_setups); rank={"A+":0,"A":1,"B":2}
            topdf["_order"]=topdf["Grade"].map(rank).fillna(5); topdf=topdf.sort_values(["_order","Score"],ascending=[True,False]).drop(columns=["_order"])
            top_show=topdf.copy()
            for c in ["Current Price","Entry Trigger","Ideal Entry","Stop","Target","4h Resistance"]: top_show[c]=top_show[c].map(lambda x:f"{x:.8g}" if pd.notna(x) else "N/A")
            for c in ["Score","15m Score","4h Score","Risk %","Risk/Reward","Distance to 4h High %"]: top_show[c]=top_show[c].map(lambda x:round(float(x),2) if pd.notna(x) else "N/A")
            st.dataframe(top_show,use_container_width=True,hide_index=True)
            st.download_button("Download topping setups CSV",topdf.to_csv(index=False),file_name="top_hunter_36_topping_setups.csv",mime="text/csv")
            for item in topdf.head(12).to_dict("records"):
                with st.expander(f"{item['Grade']} — {item['Pair']} — {item['Status']}"):
                    cols=st.columns(3); cols[0].metric("Current price",f"{item['Current Price']:.8g}"); cols[1].metric("Trigger / entry",f"{item['Entry Trigger']:.8g}"); cols[2].metric("Combined score",f"{item['Score']}/100")
                    st.write(f"**Stop:** {item['Stop']:.8g} | **Target:** {item['Target']:.8g} | **Risk/reward:** {item['Risk/Reward']:.2f}:1")
                    st.write(f"**15m score:** {item['15m Score']}/50 | **4h score:** {item['4h Score']}/50")
                    st.write(f"**Evidence:** {item['Reasons']}")
        else: st.info("No qualifying 15m + 4h topping/rollover candidates found.")

        st.subheader("🚀 Spike Hunter — 10%+ rallies / potential peaks")
        if spike_setups:
            spikedf=pd.DataFrame(spike_setups)
            tier_order={"20%+":0,"10–19.9%":1}; grade_order={"A+":0,"A":1,"B":2,"C":3}
            spikedf["_tier"]=spikedf["Spike Tier"].map(tier_order).fillna(5)
            spikedf["_grade"]=spikedf["Grade"].map(grade_order).fillna(5)
            spikedf=spikedf.sort_values(["_tier","_grade","Score","Peak Pullback %"],ascending=[True,True,False,False]).drop(columns=["_tier","_grade"])
            spike_show=spikedf.copy()
            for c in ["Peak Price","Current Price","Entry Trigger","Stop","Target"]:
                spike_show[c]=spike_show[c].map(lambda x:f"{x:.8g}" if pd.notna(x) else "N/A")
            for c in ["Score","24h Close Change %","24h Low-to-High %","Peak Pullback %","Risk %","Risk/Reward"]:
                spike_show[c]=spike_show[c].map(lambda x:round(float(x),2) if pd.notna(x) else "N/A")
            st.dataframe(spike_show,use_container_width=True,hide_index=True)
            st.download_button("Download spike hunter CSV",spikedf.to_csv(index=False),file_name="top_hunter_36_spike_candidates.csv",mime="text/csv")
            cols=st.columns(4)
            cols[0].metric("20%+ spikes",sum(x["Spike Tier"]=="20%+" for x in spike_setups))
            cols[1].metric("10–19.9% spikes",sum(x["Spike Tier"]=="10–19.9%" for x in spike_setups))
            cols[2].metric("A / A+ peak candidates",sum(x["Grade"] in ["A","A+"] for x in spike_setups))
            cols[3].metric("5m retest confirmed",sum(x["5m Retest"]=="5m RETEST CONFIRMED" for x in spike_setups))
            for item in spikedf.head(12).to_dict("records"):
                with st.expander(f"{item['Spike Tier']} | {item['Grade']} — {item['Pair']} — {item['Status']}"):
                    cols=st.columns(3)
                    cols[0].metric("24h close change",f"{item['24h Close Change %']:+.2f}%")
                    cols[1].metric("Low-to-high range",f"{item['24h Low-to-High %']:.2f}%")
                    cols[2].metric("Pullback from peak",f"{item['Peak Pullback %']:.2f}%")
                    st.write(f"**5m live check:** {item['5m Retest']} — {item['5m Detail']}")
                    st.write(f"**Evidence:** {item['Reasons']}")
        else:
            st.info("No coins currently meet the 10%+ 24h close-change or low-to-high spike threshold.")

        if market_history:
            st.subheader("Historical early-short comparison — original baseline")
            market_history.sort(key=lambda x:x["suitability"],reverse=True)
            histdf=pd.DataFrame([{"Pair":x["symbol"],"Rating":x["rating"],"Suitability":round(x["suitability"],1),"Adjusted Target %":round(x["adjusted_rate"],1),"6h Target %":round(x["within_6h"],1),"12h Target %":round(x["within_12h"],1),"24h Target %":round(x["within_24h"],1),"Matches":x["matches"],"Avg Adverse %":round(x["adverse"],2),"Target Time (min)":round(x["target_time"]) if x["target_time"] is not None else "N/A"} for x in market_history])
            st.dataframe(histdf,use_container_width=True,hide_index=True)
            st.download_button("Download historical comparison CSV",histdf.to_csv(index=False),file_name="top_hunter_36_historical_candidates.csv",mime="text/csv")
        else: st.info("No current historical early-short comparison candidates.")

        st.subheader("🧪 Walk-forward validation — original 15m baseline")
        if walk_forward_rows:
            wfdf=pd.DataFrame(walk_forward_rows)
            st.dataframe(wfdf,use_container_width=True,hide_index=True)
            st.download_button("Download walk-forward results CSV",wfdf.to_csv(index=False),file_name="top_hunter_36_walk_forward.csv",mime="text/csv")
            wf_summary=wfdf.groupby("Fold").agg(Trades=("Trades","sum"),Target_Rate=("Target %","mean"),Stop_Rate=("Stop %","mean"),Avg_Adverse=("Avg Adverse %","mean"),Net_Avg=("Net Avg %","mean")).reset_index()
            st.dataframe(wf_summary,use_container_width=True,hide_index=True)
        else:
            st.info("Walk-forward results unavailable: selected markets need at least 500 completed 15m candles and enough complete forward outcomes.")

        st.subheader("📒 Persistent paper-signal history")
        if not paper_df.empty:
            st.dataframe(paper_df.tail(100),use_container_width=True,hide_index=True)
            st.download_button("Download full paper signal log",paper_df.to_csv(index=False),file_name="top_hunter_3_6_paper_signals.csv",mime="text/csv")
            resolved=paper_df[paper_df["paper_status"].astype(str).isin(["TARGET","STOP"])]
            if not resolved.empty:
                st.caption(f"Resolved paper outcomes: {len(resolved)} | target observations: {sum(resolved['paper_status'].astype(str).str.startswith('TARGET'))} | stop observations: {sum(resolved['paper_status'].astype(str).str.startswith('STOP'))}")
        st.caption("Paper outcomes replay completed 15m candles after the signal, require the entry zone to be touched, and use stop-first handling if stop and target are touched in the same candle. The CSV is local to the running app environment; download it periodically as a backup. Actual trades are kept separate below.")

        st.subheader("🧾 Actual execution log — separate from paper results")
        actual_df=_safe_read_csv(ACTUAL_LOG_FILE)
        with st.form("actual_trade_form"):
            ac1,ac2,ac3=st.columns(3)
            actual_pair=ac1.text_input("Pair / contract",placeholder="e.g. PEPEUSDT")
            actual_engine=ac2.selectbox("Setup engine",["BREAKDOWN","TOPPING","SPIKE"])
            actual_pnl=ac3.number_input("Realized P&L (%)",value=0.0,step=0.1,format="%.2f")
            actual_notes=st.text_input("Execution notes",placeholder="Actual fill, fees, funding, slippage")
            save_actual=st.form_submit_button("Save actual trade result")
        if save_actual and actual_pair.strip():
            actual_row={"logged_utc":datetime.now(timezone.utc).isoformat(),"pair":actual_pair.strip().upper(),"engine":actual_engine,"realized_pnl_pct":actual_pnl,"notes":actual_notes}
            actual_df=pd.concat([actual_df,pd.DataFrame([actual_row])],ignore_index=True)
            actual_df.to_csv(ACTUAL_LOG_FILE,index=False)
            st.success("Actual execution result saved separately from paper signals.")
        if not actual_df.empty:
            st.dataframe(actual_df.tail(100),use_container_width=True,hide_index=True)
            st.download_button("Download actual execution log",actual_df.to_csv(index=False),file_name="top_hunter_3_6_actual_trades.csv",mime="text/csv")

        st.subheader("Original 15m baseline validation")
        validation=summarize_trades(validation_trades,cost_pct); show_summary("15m next-candle market-entry baseline",validation)
        if validation: st.caption("This is the original early-short baseline only; it does not validate the new topping detector.")
        st.caption("Top Hunter 3.6 uses OKX public USDT perpetual data matched to the BTCC contract list. Breakdown and topping engines are separate. A+ Early is watch-only; A+ Confirmed requires the live 5m break → retest → bearish rejection. Entry plans use broken structure and volatility bands to discourage chasing. No 5m historical simulation is run. Scores are rule-based rankings, not win probabilities. Walk-forward tests validate only the original 15m baseline, not the new topping or spike engines. Paper and actual results are stored separately. Paper-test and log signals before copy-trading; actual fees, funding, slippage and execution can materially change results.")
    except Exception as error:
        st.error(f"Scanner error: {str(error)}")
else:
    st.info("Press Run Top Hunter 3.6 to scan your BTCC-matched OKX pairs for breakdowns, topping setups, 10%+ spikes and live 5m retest confirmation on candidates.")
    st.markdown("""
    **Top Hunter 3.6 — Precision Breakdown + Topping + Spike Hunter**
    - BTCC-matched OKX USDT perpetual contracts; no Binance or Bybit data
    - BTC/ETH market-regime context changes ranking, never creates trade candidates
    - Exhaustion protection blocks shorts near 4h support or after an extended sell-off
    - Structure-based retest entry zones, ideal entry, distance and missed-entry / chase warnings
    - A+ Early is watch-only; A+ Confirmed requires the live 5m retest confirmation
    - Spike Hunter 2.0 adds volume climax, RSI divergence, failed-high and 24h VWAP evidence
    - Persistent local paper-signal log plus a separate actual execution log
    - Three chronological walk-forward validation windows for the original 15m baseline
    - Existing 15m breakdown detector retained, with 1h/4h confirmation and downside-room filters
    - New combined 15m + 4h swing-high / exhaustion / rollover detector
    - Separate A+, A and B topping grades; B is watch-only until a 15m low breaks
    - Entry trigger, stop and 2% target levels shown for topping candidates
    - Live 5m break/retest/rejection check shown for detected candidates; does not gate grades
    - No 5m historical retest simulation or report
    - Original 15m historical baseline retained for context only
    - Separate Spike Hunter: detects 10%+ 24h rallies; prioritizes 20%+ spikes and ranks peak/exhaustion evidence
    - Spike candidates show 24h close change, low-to-high move, pullback from peak, risk levels and live 5m retest context
    - CSV exports for breakdowns, topping candidates, spike candidates and historical comparisons
    """)