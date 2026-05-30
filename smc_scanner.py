#!/usr/bin/env python3
"""
SMC/ICT Automated Scanner — XAUUSD Multi-Timeframe
Detects BoS → CHoCH → Fibonacci Zone → FVG → Entry signals
Alerts via Telegram

Framework: BoS (STATE) → CHoCH (EVENT) → Fibo (0.618-0.786) → FVG (optional) → Entry
Risk: 0.618% per trade | RR minimum: 1:2
"""

import os
import sys
import time
import json
import logging
import argparse
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import requests
import numpy as np
import pandas as pd
from dotenv import load_dotenv

try:
    import yfinance as yf
except ImportError:
    yf = None

# ─── Constants ────────────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SIGNAL_FILE = os.path.join(SCRIPT_DIR, "active_signals.json")
LOG_FILE = os.path.join(SCRIPT_DIR, "scanner.log")

PivotWindowSize = 3          # candles each side for swing detection (LTF default)
PivotWindowSizeHTF = 5       # candles each side for 4H+ (smoother)
BufferPercent = 0.001        # 0.1% buffer for SL beyond swing
FvgLookback = 50             # candles to check for FVG
MinRR = 2.0                  # minimum risk-reward ratio
RiskPercent = 0.618          # risk per trade (%)
AlertCooldownHours = 4       # max 1 alert per pair per TF per cooldown window

TickerMap = {
    "XAUUSD": "GC=F",       # Gold futures (Yahoo Finance)
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
}

# Binance Futures pairs (USDT perpetual)
BinancePairs = {
    "BTCUSDT": "BTCUSDT",
    "ETHUSDT": "ETHUSDT",
    "BNBUSDT": "BNBUSDT",
    "SOLUSDT": "SOLUSDT",
}

TfMap = {
    "4h":  {"yf": "4h",   "limit": 200, "pivot": 5},
    "1h":  {"yf": "1h",   "limit": 200, "pivot": 3},
    "30m": {"yf": "30m",  "limit": 200, "pivot": 3},
    "15m": {"yf": "15m",  "limit": 200, "pivot": 3},
    "5m":  {"yf": "5m",   "limit": 200, "pivot": 3},
}


# ─── Logging ──────────────────────────────────────────────────────────────────

def setup_logging():
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_FILE, mode="a"),
        ],
    )
    return logging.getLogger("smc_scanner")


log = setup_logging()


# ─── Data Classes ─────────────────────────────────────────────────────────────

class Trend(Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    UNKNOWN = "unknown"


class Signal(Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    NONE = "NONE"


@dataclass
class SwingPoint:
    index: int
    price: float
    timestamp: str


@dataclass
class FVGZone:
    direction: str        # "bullish" or "bearish"
    high: float
    low: float
    index: int


@dataclass
class TradeSetup:
    pair: str
    tf: str
    bos_trend: Trend
    bos_level: float
    choch_signal: Signal
    choch_level: float
    fib_entry_low: float
    fib_entry_high: float
    sl: float
    tp1: float
    tp2: float
    rr: float
    fvg_confirmed: bool
    fvg_zone: Optional[FVGZone]
    status: str           # "ACTIVE" or "WAITING"
    current_price: float
    timestamp: str
    # Debug info
    swing_highs: list = None
    swing_lows: list = None


# ─── Alert Cooldown ───────────────────────────────────────────────────────────

def load_cooldown_db() -> dict:
    if os.path.exists(SIGNAL_FILE):
        try:
            with open(SIGNAL_FILE, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    return {}


def save_cooldown_db(db: dict):
    try:
        with open(SIGNAL_FILE, "w") as f:
            json.dump(db, f, indent=2)
    except IOError as e:
        log.warning(f"Could not save cooldown DB: {e}")


def is_in_cooldown(db: dict, pair: str, tf: str) -> bool:
    key = f"{pair}:{tf}"
    if key not in db:
        return False
    last_alert = datetime.fromisoformat(db[key])
    return (datetime.now(timezone.utc) - last_alert) < timedelta(hours=AlertCooldownHours)


def mark_alerted(db: dict, pair: str, tf: str):
    key = f"{pair}:{tf}"
    db[key] = datetime.now(timezone.utc).isoformat()
    save_cooldown_db(db)


# ─── Data Fetching ────────────────────────────────────────────────────────────

def fetch_yfinance(pair: str, tf: str, limit: int = 200) -> Optional[pd.DataFrame]:
    """Fetch OHLCV via yfinance."""
    if yf is None:
        log.warning("yfinance not installed")
        return None
    ticker = TickerMap.get(pair, pair)
    tf_cfg = TfMap.get(tf)
    if not tf_cfg:
        log.error(f"Unknown timeframe: {tf}")
        return None
    try:
        data = yf.download(
            ticker,
            period="60d" if tf in ("4h", "1h") else "7d",
            interval=tf_cfg["yf"],
            progress=False,
        )
        if data.empty:
            log.warning(f"yfinance returned empty for {ticker} {tf}")
            return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data = data.tail(limit).reset_index()
        data.rename(columns={
            "Open": "open", "High": "high", "Low": "low",
            "Close": "close", "Volume": "volume",
        }, inplace=True)
        if "Date" in data.columns:
            data.rename(columns={"Date": "timestamp"}, inplace=True)
        elif "Datetime" in data.columns:
            data.rename(columns={"Datetime": "timestamp"}, inplace=True)
        return data[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    except Exception as e:
        log.error(f"yfinance fetch error for {ticker} {tf}: {e}")
        return None


def fetch_twelvedata(pair: str, tf: str, limit: int = 200) -> Optional[pd.DataFrame]:
    """Fetch OHLCV via Twelve Data API."""
    api_key = os.getenv("TWELVEDATA_API_KEY")
    if not api_key:
        return None
    td_map = {"4h": "4h", "1h": "1h", "30m": "30min", "15m": "15min", "5m": "5min"}
    interval = td_map.get(tf)
    if not interval:
        return None
    try:
        symbol = pair[:3] + "/" + pair[3:]
        url = (
            f"https://api.twelvedata.com/time_series"
            f"?symbol={symbol}&interval={interval}&outputsize={limit}"
            f"&apikey={api_key}"
        )
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        raw = resp.json()
        if "values" not in raw:
            log.warning(f"Twelve Data no values: {raw.get('message', 'unknown')}")
            return None
        df = pd.DataFrame(raw["values"])
        df.rename(columns={"datetime": "timestamp"}, inplace=True)
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    except Exception as e:
        log.error(f"Twelve Data error: {e}")
        return None


def fetch_binance(pair: str, tf: str, limit: int = 200) -> Optional[pd.DataFrame]:
    """Fetch OHLCV from Binance Futures API (USDT perpetual)."""
    symbol = BinancePairs.get(pair, pair)
    tf_map = {
        "4h": "4h", "1h": "1h", "30m": "30m",
        "15m": "15m", "5m": "5m",
    }
    interval = tf_map.get(tf)
    if not interval:
        log.error(f"Unknown timeframe for Binance: {tf}")
        return None
    try:
        url = "https://fapi.binance.com/fapi/v1/klines"
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        raw = resp.json()
        if not raw:
            log.warning(f"Binance returned empty for {symbol} {tf}")
            return None
        # Kline format: [openTime, open, high, low, close, volume, ...]
        rows = []
        for k in raw:
            rows.append({
                "timestamp": datetime.fromtimestamp(k[0] / 1000, tz=timezone.utc).isoformat(),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            })
        df = pd.DataFrame(rows)
        log.info(f"Binance fetch: {symbol} {tf} → {len(df)} candles")
        return df
    except Exception as e:
        log.error(f"Binance fetch error for {symbol} {tf}: {e}")
        return None


def fetch_ohlcv(pair: str, tf: str) -> Optional[pd.DataFrame]:
    """Fetch with auto-detection: Binance for crypto, yfinance for forex."""
    tf_cfg = TfMap.get(tf, {"limit": 200})
    limit = tf_cfg.get("limit", 200)

    # Crypto pairs → Binance Futures
    if pair in BinancePairs or pair.endswith("USDT"):
        df = fetch_binance(pair, tf, limit)
        if df is not None and len(df) >= 20:
            return df
        log.warning(f"Binance failed for {pair} {tf}")
        return None

    # Forex/commodities → yfinance
    df = fetch_yfinance(pair, tf, limit)
    if df is not None and len(df) >= 20:
        return df
    log.info(f"Trying Twelve Data fallback for {pair} {tf}")
    return fetch_twelvedata(pair, tf, limit)


# ─── Swing Detection (N-candle pivot) ────────────────────────────────────────

def detect_swings(df: pd.DataFrame, tf: str = "4h"):
    """
    Detect swing highs and lows using N-candle pivot method.
    Window size adapts to timeframe (HTF = smoother, LTF = more sensitive).
    Returns lists of SwingPoint.
    """
    tf_cfg = TfMap.get(tf, {"pivot": 3})
    window = tf_cfg.get("pivot", PivotWindowSize)

    highs_list: list[SwingPoint] = []
    lows_list: list[SwingPoint] = []
    n = len(df)

    for i in range(window, n - window):
        h = df["high"].iloc[i]
        l = df["low"].iloc[i]

        is_high = all(
            h >= df["high"].iloc[i - j] and h >= df["high"].iloc[i + j]
            for j in range(1, window + 1)
        )
        is_low = all(
            l <= df["low"].iloc[i - j] and l <= df["low"].iloc[i + j]
            for j in range(1, window + 1)
        )

        ts = str(df["timestamp"].iloc[i]) if "timestamp" in df.columns else str(i)

        if is_high:
            highs_list.append(SwingPoint(index=i, price=float(h), timestamp=ts))
        if is_low:
            lows_list.append(SwingPoint(index=i, price=float(l), timestamp=ts))

    return highs_list, lows_list


def _swing_sequence(swings: list[SwingPoint], lookback: int = 5) -> str:
    """
    Analyze recent swing sequence.
    Returns: "HH", "LH", "HL", "LL", or "MIXED"
    Uses last `lookback` swings.
    """
    if len(swings) < 2:
        return "UNKNOWN"

    recent = swings[-lookback:] if len(swings) >= lookback else swings
    higher_count = 0
    lower_count = 0

    for i in range(1, len(recent)):
        if recent[i].price > recent[i - 1].price:
            higher_count += 1
        elif recent[i].price < recent[i - 1].price:
            lower_count += 1

    if higher_count > lower_count:
        return "RISING"   # HH or HL pattern
    elif lower_count > higher_count:
        return "FALLING"  # LH or LL pattern
    else:
        return "MIXED"


# ─── Step 1: BoS Detection ───────────────────────────────────────────────────

def detect_bos(
    df: pd.DataFrame,
    swing_highs: list[SwingPoint],
    swing_lows: list[SwingPoint],
) -> tuple[Trend, Optional[float], str]:
    """
    BoS (Break of Structure) — STATE
    Returns (trend, bos_level, explanation)

    Logic:
    1. First determine the structural trend from swing sequence
    2. Then check if price broke a key structural level
    3. BoS = price breaking a swing level that aligns with or reverses the trend
    """
    if not swing_highs or not swing_lows:
        return Trend.UNKNOWN, None, "no swings"

    last_close = float(df["close"].iloc[-1])
    high_seq = _swing_sequence(swing_highs)
    low_seq = _swing_sequence(swing_lows)

    # Determine structural trend from swing sequences
    if high_seq == "RISING" and low_seq == "RISING":
        struct_trend = Trend.BULLISH
    elif high_seq == "FALLING" and low_seq == "FALLING":
        struct_trend = Trend.BEARISH
    elif high_seq == "RISING":
        struct_trend = Trend.BULLISH
    elif low_seq == "FALLING":
        struct_trend = Trend.BEARISH
    else:
        struct_trend = Trend.UNKNOWN

    # Check for BoS — price breaking recent swing levels
    # For bullish BoS: price breaks above the most recent swing high
    if swing_highs:
        last_sh = swing_highs[-1]
        if last_close > last_sh.price:
            # Is this a trend continuation or reversal?
            if struct_trend == Trend.BEARISH:
                return Trend.BULLISH, last_sh.price, f"bullish BoS (reversal) above LH {last_sh.price:.2f}"
            else:
                return Trend.BULLISH, last_sh.price, f"bullish BoS above SH {last_sh.price:.2f}"

    # For bearish BoS: price breaks below the most recent swing low
    if swing_lows:
        last_sl = swing_lows[-1]
        if last_close < last_sl.price:
            if struct_trend == Trend.BULLISH:
                return Trend.BEARISH, last_sl.price, f"bearish BoS (reversal) below HL {last_sl.price:.2f}"
            else:
                return Trend.BEARISH, last_sl.price, f"bearish BoS below SL {last_sl.price:.2f}"

    # No BoS — return structural trend
    return struct_trend, None, f"structural: highs={high_seq}, lows={low_seq}"


# ─── Step 2: CHoCH Detection ─────────────────────────────────────────────────

def detect_choch(
    df: pd.DataFrame,
    trend: Trend,
    swing_highs: list[SwingPoint],
    swing_lows: list[SwingPoint],
) -> tuple[Signal, Optional[float], Optional[SwingPoint], Optional[SwingPoint]]:
    """
    CHoCH (Change of Character) — EVENT

    Logic:
    - BoS bearish (downtrend): look for price breaking above a recent lower high → LONG
    - BoS bullish (uptrend): look for price breaking below a recent higher low → SHORT

    ONLY checks the last 3 swings (recent structure), not historical swings.

    Returns (signal, choch_level, fib_from, fib_to)
    fib_from and fib_to are used to draw the Fibonacci retracement.
    """
    if trend == Trend.UNKNOWN or not swing_highs or not swing_lows:
        return Signal.NONE, None, None, None

    last_close = float(df["close"].iloc[-1])

    # Only look at the last 3 swings (recent structure)
    recent_sh = swing_highs[-3:] if len(swing_highs) >= 3 else swing_highs
    recent_sl = swing_lows[-3:] if len(swing_lows) >= 3 else swing_lows

    if trend == Trend.BEARISH:
        # ─── LONG Setup ───
        # In a downtrend, CHoCH = price breaks above a recent lower high
        # Find the lowest recent swing high (most likely to be broken first)
        candidates = sorted(recent_sh, key=lambda s: s.price)
        for sh in candidates:
            if last_close > sh.price:
                # Find the swing low right before this swing high for fib
                fib_from = None
                for sl in reversed(swing_lows):
                    if sl.index < sh.index:
                        fib_from = sl
                        break
                if fib_from and fib_from.index > sh.index - 60:  # max 60 candles apart
                    return Signal.LONG, sh.price, fib_from, sh

    elif trend == Trend.BULLISH:
        # ─── SHORT Setup ───
        # In an uptrend, CHoCH = price breaks below a recent higher low
        # Find the highest recent swing low (most likely to be broken first)
        candidates = sorted(recent_sl, key=lambda s: s.price, reverse=True)
        for sl_point in candidates:
            if last_close < sl_point.price:
                # Find the swing high right before this swing low for fib
                fib_from = None
                for sh in reversed(swing_highs):
                    if sh.index < sl_point.index:
                        fib_from = sh
                        break
                if fib_from and fib_from.index > sl_point.index - 60:  # max 60 candles apart
                    return Signal.SHORT, sl_point.price, fib_from, sl_point

    return Signal.NONE, None, None, None


# ─── Step 3: Fibonacci Zone ──────────────────────────────────────────────────

def calc_fibonacci(
    signal: Signal,
    swing_from: Optional[SwingPoint],
    swing_to: Optional[SwingPoint],
) -> tuple[float, float, float, float, float]:
    """
    Calculate Fibonacci entry zone from CHoCH swings.
    Returns (entry_618, entry_786, sl, tp1, tp2)
    """
    if swing_from is None or swing_to is None:
        return 0, 0, 0, 0, 0

    if signal == Signal.LONG:
        # Fib from swing low (from) to swing high (to)
        low = swing_from.price
        high = swing_to.price
        diff = high - low
        if diff <= 0:
            return 0, 0, 0, 0, 0
        entry_618 = high - diff * 0.618
        entry_786 = high - diff * 0.786
        sl = low - low * BufferPercent
        risk = entry_618 - sl
        if risk <= 0:
            return 0, 0, 0, 0, 0
        tp1 = entry_618 + risk * MinRR
        tp2 = high
        return entry_618, entry_786, sl, tp1, tp2

    elif signal == Signal.SHORT:
        # Fib from swing high (from) to swing low (to)
        high = swing_from.price
        low = swing_to.price
        diff = high - low
        if diff <= 0:
            return 0, 0, 0, 0, 0
        entry_618 = low + diff * 0.618
        entry_786 = low + diff * 0.786
        sl = high + high * BufferPercent
        risk = sl - entry_618
        if risk <= 0:
            return 0, 0, 0, 0, 0
        tp1 = entry_618 - risk * MinRR
        tp2 = low
        return entry_618, entry_786, sl, tp1, tp2

    return 0, 0, 0, 0, 0


# ─── Step 4: FVG Detection ───────────────────────────────────────────────────

def detect_fvg(
    df: pd.DataFrame,
    signal: Signal,
    entry_low: float,
    entry_high: float,
) -> tuple[bool, Optional[FVGZone]]:
    """
    Check for Fair Value Gaps within the Fibonacci entry zone.
    Bullish FVG: candle[i-1].high < candle[i+1].low (gap up)
    Bearish FVG: candle[i-1].low > candle[i+1].high (gap down)
    """
    if entry_low == 0 and entry_high == 0:
        return False, None

    lookback = min(FvgLookback, len(df) - 2)
    for i in range(len(df) - lookback, len(df) - 1):
        if i < 1:
            continue
        prev_high = float(df["high"].iloc[i - 1])
        next_low = float(df["low"].iloc[i + 1])
        prev_low = float(df["low"].iloc[i - 1])
        next_high = float(df["high"].iloc[i + 1])

        # Bullish FVG
        if signal == Signal.LONG and prev_high < next_low:
            fvg_low = prev_high
            fvg_high = next_low
            if fvg_low <= entry_high and fvg_high >= entry_low:
                return True, FVGZone("bullish", fvg_high, fvg_low, i)

        # Bearish FVG
        if signal == Signal.SHORT and prev_low > next_high:
            fvg_low = next_high
            fvg_high = prev_low
            if fvg_low <= entry_high and fvg_high >= entry_low:
                return True, FVGZone("bearish", fvg_high, fvg_low, i)

    return False, None


# ─── Step 5: Build Trade Setup ───────────────────────────────────────────────

def analyze(pair: str, tf: str, debug: bool = False) -> Optional[TradeSetup]:
    """Run full SMC analysis on a single pair/TF."""
    df = fetch_ohlcv(pair, tf)
    if df is None or len(df) < 20:
        log.warning(f"Insufficient data for {pair} {tf}")
        return None

    current_price = float(df["close"].iloc[-1])
    ts = str(df["timestamp"].iloc[-1]) if "timestamp" in df.columns else ""

    # Step 1: Swings + BoS
    swing_highs, swing_lows = detect_swings(df, tf)
    if not swing_highs or not swing_lows:
        log.info(f"No swings detected for {pair} {tf}")
        return None

    bos_trend, bos_level, bos_explain = detect_bos(df, swing_highs, swing_lows)

    if debug:
        log.info(f"  [DEBUG] {pair} {tf}: {bos_explain}")
        log.info(f"  [DEBUG] Swings: {len(swing_highs)} highs, {len(swing_lows)} lows")
        if swing_highs:
            log.info(f"  [DEBUG] Last 3 SH: {[(s.index, round(s.price,2)) for s in swing_highs[-3:]]}")
        if swing_lows:
            log.info(f"  [DEBUG] Last 3 SL: {[(s.index, round(s.price,2)) for s in swing_lows[-3:]]}")

    # Step 2: CHoCH
    choch_signal, choch_level, fib_from, fib_to = detect_choch(
        df, bos_trend, swing_highs, swing_lows
    )

    if debug:
        log.info(f"  [DEBUG] CHoCH: {choch_signal.value} @ {choch_level}")
        if fib_from and fib_to:
            log.info(f"  [DEBUG] Fib from: {fib_from.price:.2f} to: {fib_to.price:.2f}")

    # Step 3: Fibonacci
    entry_618, entry_786, sl, tp1, tp2 = calc_fibonacci(choch_signal, fib_from, fib_to)

    # Step 4: FVG
    fvg_ok, fvg_zone = detect_fvg(df, choch_signal, entry_786, entry_618)

    # Step 5: Entry status
    status = "WAITING"
    if choch_signal != Signal.NONE:
        zone_low = min(entry_618, entry_786)
        zone_high = max(entry_618, entry_786)
        if zone_low <= current_price <= zone_high:
            status = "ACTIVE"
        elif choch_signal == Signal.LONG and current_price < zone_low:
            status = "ACTIVE"
        elif choch_signal == Signal.SHORT and current_price > zone_high:
            status = "ACTIVE"

    # Calculate RR
    rr = 0.0
    if sl != 0:
        if choch_signal == Signal.LONG:
            risk = entry_618 - sl
            reward = tp1 - entry_618
        elif choch_signal == Signal.SHORT:
            risk = sl - entry_618
            reward = entry_618 - tp1
        else:
            risk = 0
            reward = 0
        if risk > 0:
            rr = round(reward / risk, 2)

    return TradeSetup(
        pair=pair,
        tf=tf,
        bos_trend=bos_trend,
        bos_level=bos_level or 0.0,
        choch_signal=choch_signal,
        choch_level=choch_level or 0.0,
        fib_entry_low=round(min(entry_618, entry_786), 2),
        fib_entry_high=round(max(entry_618, entry_786), 2),
        sl=round(sl, 2),
        tp1=round(tp1, 2),
        tp2=round(tp2, 2),
        rr=rr,
        fvg_confirmed=fvg_ok,
        fvg_zone=fvg_zone,
        status=status,
        current_price=current_price,
        timestamp=ts,
        swing_highs=swing_highs,
        swing_lows=swing_lows,
    )


# ─── Telegram Alert ───────────────────────────────────────────────────────────

def format_alert(s: TradeSetup) -> str:
    fvg_str = "✅ Ya" if s.fvg_confirmed else "❌ Tidak"
    bos_level_str = f"{s.bos_level:.2f}" if s.bos_level else "N/A"
    choch_level_str = f"{s.choch_level:.2f}" if s.choch_level else "N/A"
    rr_str = f"1:{s.rr:.1f}" if s.rr > 0 else "N/A"

    return (
        f"🔔 SMC SIGNAL — {s.pair} {s.tf}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"① BoS: {s.bos_trend.value} @ {bos_level_str}\n"
        f"② CHoCH: {s.choch_signal.value} @ {choch_level_str}\n"
        f"③ Fibo Entry: {s.fib_entry_low:.2f} – {s.fib_entry_high:.2f}\n"
        f"   SL: {s.sl:.2f} | TP1: {s.tp1:.2f} | TP2: {s.tp2:.2f}\n"
        f"   RR: {rr_str}\n"
        f"④ FVG: {fvg_str}\n"
        f"⑤ Status: {s.status}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"Current: {s.current_price:.2f}\n"
        f"Risk: {RiskPercent}% | {s.timestamp}"
    )


def send_telegram(text: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        log.error("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set")
        return False
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        resp = requests.post(url, json={
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
        }, timeout=10)
        if resp.status_code == 200:
            log.info("Telegram alert sent")
            return True
        else:
            log.error(f"Telegram API error: {resp.status_code} {resp.text}")
            return False
    except Exception as e:
        log.error(f"Telegram send failed: {e}")
        return False


# ─── Scanner Loop ─────────────────────────────────────────────────────────────

def scan_once(
    pairs: list[str],
    tfs: list[str],
    send: bool = True,
    debug: bool = False,
) -> list[TradeSetup]:
    """Run one scan pass across all pairs and timeframes."""
    cooldown_db = load_cooldown_db()
    results: list[TradeSetup] = []
    alerts_sent = 0

    for pair in pairs:
        for tf in tfs:
            log.info(f"Scanning {pair} {tf}...")
            setup = analyze(pair, tf, debug=debug)
            if setup is None:
                continue
            results.append(setup)

            log.info(
                f"  {pair} {tf}: BoS={setup.bos_trend.value} "
                f"CHoCH={setup.choch_signal.value} "
                f"Status={setup.status} RR={setup.rr}"
            )

            if debug:
                sh = setup.swing_highs or []
                sl_pts = setup.swing_lows or []
                if sh:
                    log.info(f"  [DEBUG] Swing H: {[(s.index, round(s.price,1)) for s in sh[-5:]]}")
                if sl_pts:
                    log.info(f"  [DEBUG] Swing L: {[(s.index, round(s.price,1)) for s in sl_pts[-5:]]}")

            # Send alert if ACTIVE and not in cooldown
            if send and setup.status == "ACTIVE" and setup.rr >= MinRR:
                if not is_in_cooldown(cooldown_db, pair, tf):
                    alert_text = format_alert(setup)
                    if send_telegram(alert_text):
                        mark_alerted(cooldown_db, pair, tf)
                        alerts_sent += 1
                else:
                    log.info(f"  {pair} {tf}: In cooldown, skipping alert")

    log.info(f"Scan complete. {len(results)} setups found, {alerts_sent} alerts sent.")
    return results


def run_daemon(pairs: list[str], tfs: list[str], interval: int, debug: bool = False):
    """Run scanner in continuous loop."""
    log.info(f"Starting daemon mode. Interval: {interval}s | Pairs: {pairs} | TFs: {tfs}")
    while True:
        try:
            scan_once(pairs, tfs, debug=debug)
        except KeyboardInterrupt:
            log.info("Daemon stopped by user")
            break
        except Exception as e:
            log.error(f"Scan error: {e}", exc_info=True)
        log.info(f"Next scan in {interval}s...")
        time.sleep(interval)


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="SMC/ICT Automated Scanner — XAUUSD Multi-TF"
    )
    parser.add_argument(
        "--daemon", action="store_true",
        help="Run continuously with interval",
    )
    parser.add_argument(
        "--once", action="store_true",
        help="Single scan and exit",
    )
    parser.add_argument(
        "--tf", nargs="+", default=["4h", "1h", "30m", "15m", "5m"],
        help="Timeframes to scan (default: all)",
    )
    parser.add_argument(
        "--pair", nargs="+", default=["XAUUSD", "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT"],
        help="Pairs to scan (default: XAUUSD + crypto)",
    )
    parser.add_argument(
        "--interval", type=int, default=300,
        help="Scan interval in seconds for daemon mode (default: 300)",
    )
    parser.add_argument(
        "--no-send", action="store_true",
        help="Analyze only, don't send Telegram alerts",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output results as JSON",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Show detailed swing/BoS/CHoCH analysis",
    )

    args = parser.parse_args()

    if not args.daemon and not args.once:
        parser.print_help()
        print("\nExample: python smc_scanner.py --once --pair XAUUSD --tf 4h 1h")
        sys.exit(0)

    if args.daemon:
        run_daemon(args.pair, args.tf, args.interval, debug=args.debug)
    else:
        results = scan_once(args.pair, args.tf, send=not args.no_send, debug=args.debug)
        if args.json:
            import dataclasses
            out = []
            for r in results:
                d = dataclasses.asdict(r)
                d["bos_trend"] = r.bos_trend.value
                d["choch_signal"] = r.choch_signal.value
                d.pop("fvg_zone", None)
                d.pop("swing_highs", None)
                d.pop("swing_lows", None)
                out.append(d)
            print(json.dumps(out, indent=2))
        else:
            if not results:
                print("No setups found.")
            for r in results:
                print(format_alert(r))
                print()


if __name__ == "__main__":
    main()
