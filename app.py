
import time
import requests
import streamlit as st
import pandas as pd
import numpy as np

# ============================================================
# TOP HUNTER 2.4 - COPY TRADING OPTIMIZER
# Data source: OKX public market data
# ============================================================

st.set_page_config(
    page_title="Top Hunter 2.4",
    page_icon="🎯",
    layout="wide"
)

BASE_URL = "https://openapi.okx.com"
BAR = "15m"
CANDLE_LIMIT = 300
MAX_HOLD_BARS = 96
TARGET_PCT = 2.0
STOP_LIMITS = [0.75, 1.0, 1.25, 1.5]


# ============================================================
# API FUNCTIONS
# ============================================================

def get_json(path, params=None):
    url = BASE_URL + path

    response = requests.get(
        url,
        params=params,
        timeout=15
    )

    response.raise_for_status()
    result = response.json()

    if result.get("code") != "0":
        raise ValueError(
            result.get("msg", "OKX API error")
        )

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

    ticker_map = {
        item["instId"]: item
        for item in tickers
    }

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
            volume = float(
                ticker.get("volCcy24h", 0)
            )

            price = float(ticker.get("last", 0))

            if price <= 0:
                continue

            markets.append({
                "symbol": symbol,
                "volume": volume,
                "price": price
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
    candles = get_json(
        "/api/v5/market/candles",
        {
            "instId": symbol,
            "bar": BAR,
            "limit": str(CANDLE_LIMIT)
        }
    )

    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(
        candles,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "volume_currency",
            "volume_quote",
            "confirm"
        ]
    )

    for column in [
        "open", "high", "low",
        "close", "volume"
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["timestamp"] = pd.to_numeric(
        df["timestamp"],
        errors="coerce"
    )

    df = df[df["confirm"] == "1"].copy()

    df = df.dropna(
        subset=["open", "high", "low", "close"]
    )

    df = df.sort_values("timestamp")
    df = df.reset_index(drop=True)

    return df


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

    change = data["close"].diff()

    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)

    avg_gain = gains.rolling(14).mean()
    avg_loss = losses.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    data["rsi"] = 100 - (
        100 / (1 + rs)
    )

    data["rsi"] = data["rsi"].fillna(50)

    data["change_15m"] = (
        data["close"].pct_change() * 100
    )

    data["previous_high"] = (
        data["high"]
        .shift(1)
        .rolling(20)
        .max()
    )

    data["previous_volume"] = (
        data["volume"]
        .shift(1)
        .rolling(20)
        .mean()
    )

    data["volume_ratio"] = (
        data["volume"] /
        data["previous_volume"].replace(0, np.nan)
    )

    data["volume_ratio"] = (
        data["volume_ratio"].fillna(0)
    )

    data["resistance_gap"] = (
        (data["previous_high"] - data["close"])
        / data["previous_high"]
        * 100
    )

    data["ema9_distance"] = (
        (data["close"] - data["ema9"])
        / data["ema9"]
        * 100
    )

    return data.replace(
        [np.inf, -np.inf],
        np.nan
    )


# ============================================================
# EARLY SHORT DETECTION
# ============================================================

def is_early_signal(row):
    values = [
        row["ema9"],
        row["ema21"],
        row["rsi"],
        row["resistance_gap"],
        row["ema9_distance"],
        row["change_15m"]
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


# ============================================================
# SCORING
# ============================================================

def calculate_scores(row):

    trend_score = 0

    if row["ema9"] < row["ema21"]:
        trend_score += 30

    if row["close"] < row["ema21"]:
        trend_score += 20

    rsi_score = max(
        0,
        25 - abs(row["rsi"] - 48) * 0.8
    )

    volume_score = min(
        15,
        row["volume_ratio"] * 5
    )

    entry_score = min(
        100,
        round(
            trend_score
            + rsi_score
            + volume_score
        )
    )

    resistance_score = max(
        0,
        min(
            20,
            round(
                20 - abs(
                    row["resistance_gap"] - 1.5
                ) * 5
            )
        )
    )

    copy_score = min(
        100,
        round(
            entry_score * 0.85
            + resistance_score
        )
    )

    # Technical safety screening score.
    # This is a heuristic, not a probability.

    ema_penalty = min(
        35,
        abs(row["ema9_distance"]) * 15
    )

    rsi_penalty = min(
        30,
        abs(row["rsi"] - 50) * 1.2
    )

    momentum_penalty = min(
        20,
        abs(row["change_15m"]) * 8
    )

    copy_safety_score = max(
        0,
        min(
            100,
            round(
                100
                - ema_penalty
                - rsi_penalty
                - momentum_penalty
            )
        )
    )

    # Combined ranking.

    copy_quality_score = round(
        copy_score * 0.65
        + copy_safety_score * 0.35
    )

    if copy_quality_score >= 80:
        rating = "A"

    elif copy_quality_score >= 65:
        rating = "B"

    else:
        rating = "C"

    return {
        "entry_score": entry_score,
        "resistance_score": resistance_score,
        "copy_score": copy_score,
        "copy_safety_score": copy_safety_score,
        "copy_quality_score": copy_quality_score,
        "rating": rating
    }


# ============================================================
# LIVE MARKET ANALYSIS
# ============================================================

def analyze_market(symbol, df):

    if len(df) < 50:
        return None

    data = add_indicators(df)
    row = data.iloc[-1]

    scores = calculate_scores(row)

    if is_early_signal(row):
        setup = "EARLY SHORT"

    elif (
        row["ema9"] < row["ema21"]
        and row["close"] < row["ema21"]
    ):
        setup = "DEVELOPING"

    elif row["close"] < row["ema21"]:
        setup = "LATE"

    else:
        setup = "WATCH"

    return {
        "Pair": symbol,
        "Price": round(row["close"], 8),
        "RSI": round(row["rsi"], 1),
        "Volume Ratio": round(row["volume_ratio"], 2),
        "15m Change %": round(row["change_15m"], 2),
        "Entry Score": scores["entry_score"],
        "Resistance Score": scores["resistance_score"],
        "Copy Score": scores["copy_score"],
        "Copy Safety": scores["copy_safety_score"],
        "Copy Quality": scores["copy_quality_score"],
        "Rating": scores["rating"],
        "Setup": setup,
        "Resistance Gap %": round(row["resistance_gap"], 2),
        "EMA9 Distance %": round(row["ema9_distance"], 2)
    }


# ============================================================
# HISTORICAL SIGNAL COLLECTION
# ============================================================

def find_historical_signals(symbol, df):

    data = add_indicators(df)

    signals = []

    for i in range(
        25,
        len(data) - MAX_HOLD_BARS
    ):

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
            "data": data
        })

    return signals


# ============================================================
# BACKTEST
# ============================================================

def test_trade(signal, stop_pct):

    data = signal["data"]

    entry_index = signal["entry_index"]
    entry = signal["entry_price"]

    stop_price = entry * (
        1 + stop_pct / 100
    )

    target_price = entry * (
        1 - TARGET_PCT / 100
    )

    end_index = min(
        entry_index + MAX_HOLD_BARS,
        len(data)
    )

    max_adverse = 0
    max_favourable = 0

    outcome = "TIMEOUT"
    duration = MAX_HOLD_BARS * 15

    for j in range(
        entry_index,
        end_index
    ):

        candle = data.iloc[j]

        high = float(candle["high"])
        low = float(candle["low"])

        adverse = (
            (high - entry) / entry * 100
        )

        favourable = (
            (entry - low) / entry * 100
        )

        max_adverse = max(
            max_adverse,
            adverse
        )

        max_favourable = max(
            max_favourable,
            favourable
        )

        duration = (
            j - entry_index + 1
        ) * 15

        hit_stop = high >= stop_price
        hit_target = low <= target_price

        # Conservative rule:
        # If both are touched in one candle,
        # count the stop first.

        if hit_stop:
            outcome = "STOP"

            break

        if hit_target:
            outcome = "TARGET"

            break

    return {
        "Outcome": outcome,
        "Adverse": max_adverse,
        "Favourable": max_favourable,
        "Duration": duration
    }


def run_backtest(signals):

    results = []

    for stop_pct in STOP_LIMITS:

        for signal in signals:

            trade = test_trade(
                signal,
                stop_pct
            )

            results.append({
                "Stop": stop_pct,
                **trade
            })

    return pd.DataFrame(results)


def summarize_backtest(results):

    summaries = []

    for stop_pct in STOP_LIMITS:

        group = results[
            results["Stop"] == stop_pct
        ]

        tested = len(group)

        if tested == 0:
            continue

        targets = (
            group["Outcome"] == "TARGET"
        ).sum()

        stops = (
            group["Outcome"] == "STOP"
        ).sum()

        timeouts = (
            group["Outcome"] == "TIMEOUT"
        ).sum()

        summaries.append({
            "Stop Loss %": stop_pct,
            "Signals Tested": tested,
            "Targets": int(targets),
            "Stops": int(stops),
            "Timeouts": int(timeouts),
            "Target Rate %": round(
                targets / tested * 100,
                1
            ),
            "Average Adverse %": round(
                group["Adverse"].mean(),
                2
            ),
            "Average Favourable %": round(
                group["Favourable"].mean(),
                2
            ),
            "Average Duration (min)": round(
                group["Duration"].mean(),
                0
            )
        })

    return pd.DataFrame(summaries)


# ============================================================
# STREAMLIT INTERFACE
# ============================================================

st.title("🎯 Top Hunter 2.4")

st.caption(
    "OKX USDT perpetual scanner | "
    "Early short detection | Copy trading optimizer"
)

st.info(
    "Copy-trading benchmark: 1.0% stop, "
    "2.0% target, maximum 24-hour hold. "
    "These are research settings, not trading instructions."
)

market_count = st.slider(
    "Markets to scan",
    min_value=20,
    max_value=100,
    value=40,
    step=10
)

run_scan = st.button(
    "RUN TOP HUNTER",
    type="primary"
)

if run_scan:

    st.cache_data.clear()

    live_results = []
    all_signals = []
    market_errors = []

    progress = st.progress(0)
    status = st.empty()

    try:
        markets = get_markets()

    except Exception as error:
        st.error(
            f"Unable to retrieve OKX markets: {error}"
        )
        st.stop()

    markets = markets[:market_count]

    if not markets:
        st.error("No eligible USDT markets returned.")
        st.stop()

    total = len(markets)

    for number, market in enumerate(markets):

        symbol = market["symbol"]

        status.text(
            f"Scanning {symbol} "
            f"({number + 1}/{total})"
        )

        try:
            df = get_candles(symbol)

            if len(df) >= 120:

                analysis = analyze_market(
                    symbol,
                    df
                )

                if analysis:
                    live_results.append(analysis)

                signals = find_historical_signals(
                    symbol,
                    df
                )

                all_signals.extend(signals)

        except Exception as error:
            market_errors.append(
                f"{symbol}: {error}"
            )

        progress.progress(
            (number + 1) / total
        )

        time.sleep(0.08)

    status.text("Scan complete.")

    if live_results:

        live_df = pd.DataFrame(
            live_results
        )

        live_df = live_df.sort_values(
            "Copy Quality",
            ascending=False
        )

        st.session_state["live_results"] = live_df

    else:
        st.warning(
            "No market results returned. "
            "Check the market data connection."
        )

    st.session_state["signals"] = all_signals

    st.session_state["market_errors"] = market_errors

    st.session_state["scan_complete"] = True


# ============================================================
# LIVE RESULTS
# ============================================================

if st.session_state.get("scan_complete"):

    live_df = st.session_state.get(
        "live_results",
        pd.DataFrame()
    )

    signals = st.session_state.get(
        "signals",
        []
    )

    if not live_df.empty:

        st.subheader("Live Market Results")

        st.metric(
            "Markets analyzed",
            len(live_df)
        )

        early = live_df[
            live_df["Setup"] == "EARLY SHORT"
        ]

        developing = live_df[
            live_df["Setup"] == "DEVELOPING"
        ]

        late = live_df[
            live_df["Setup"] == "LATE"
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Early Shorts",
            len(early)
        )

        col2.metric(
            "Developing",
            len(developing)
        )

        col3.metric(
            "Late",
            len(late)
        )

        st.subheader("Copy Trading Shortlist")

        shortlist = live_df[
            live_df["Setup"] == "EARLY SHORT"
        ].copy()

        shortlist = shortlist[
            shortlist["Rating"].isin(["A", "B"])
        ]

        shortlist = shortlist.sort_values(
            "Copy Quality",
            ascending=False
        )

        if shortlist.empty:
            st.info(
                "No A/B-rated early shorts currently qualify."
            )
        else:
            st.dataframe(
                shortlist,
                use_container_width=True,
                hide_index=True
            )

        st.subheader("All Market Results")

        st.dataframe(
            live_df,
            use_container_width=True,
            hide_index=True
        )

        csv = live_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download market results CSV",
            csv,
            "top_hunter_results.csv",
            "text/csv"
        )

    # ========================================================
    # HISTORICAL BACKTEST RESULTS
    # ========================================================

    st.divider()

    st.subheader("Historical Copy Trading Backtest")

    st.write(
        f"Historical signals found: **{len(signals):,}**"
    )

    if signals:

        with st.spinner(
            "Testing all four stop-loss settings..."
        ):

            results = run_backtest(signals)

            summary = summarize_backtest(results)

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "All four stop settings use the same historical "
            "signal set. Entry is the next candle open. "
            "A stop is counted first if stop and target "
            "are touched in the same candle. "
            "Signals may overlap. Results exclude fees, "
            "slippage and funding."
        )

        st.subheader("Provisional Copy Trading Benchmark")

        benchmark = summary[
            summary["Stop Loss %"] == 1.0
        ]

        if not benchmark.empty:

            row = benchmark.iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Target rate",
                f'{row["Target Rate %"]}%'
            )

            col2.metric(
                "Average adverse",
                f'{row["Average Adverse %"]}%'
            )

            col3.metric(
                "Average duration",
                f'{int(row["Average Duration (min)"])} min'
            )

        st.download_button(
            "Download backtest results CSV",
            results.to_csv(index=False).encode("utf-8"),
            "top_hunter_backtest.csv",
            "text/csv"
        )

    else:

        st.warning(
            "No complete historical signals were found "
            "in the available candle history."
        )

    errors = st.session_state.get(
        "market_errors",
        []
    )

    if errors:

        with st.expander(
            f"Market data issues ({len(errors)})"
        ):
            for error in errors[:30]:
                st.write(error)

else:

    st.info(
        "Choose the number of markets and press "
        "'RUN TOP HUNTER' to begin."
    )

st.divider()

st.caption(
    "Top Hunter 2.4 | Research and screening tool only. "
    "It does not place trades or guarantee results."
)
