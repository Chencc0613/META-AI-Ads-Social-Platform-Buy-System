# ============================================================
# META-ONLY AI ADS + SOCIAL PLATFORM BUY SYSTEM
# Version: AI-ad-efficiency-adjusted PEG + Family Apps FCF + Llama/Reels Driver Score
#
# - Only holding: META
# - Cash buy only by default
# - No stock pool / No hedge / No auto order
# - MA50 + MA200 balanced trend system
# - PE valuation scale tuned for META reinvestment profile
# - ADS/AI-adjusted normalized PEG valuation scale
# - META CapEx burden signal + AI ad efficiency manual overlay
# - Driver score: AI ad efficiency, Reels/engagement, AI CapEx burden, Llama/AI agents, margin/FCF, regulatory/safety risk, valuation/macro
# - Macro dashboard via yfinance only: no pandas_datareader / no FRED dependency
# - Output only BUY / HOLD
# ============================================================

from __future__ import annotations

import warnings
from datetime import datetime
from typing import Any, Dict, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf

pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 180)

CORE_TICKER = "META"
BENCH_TICKER = "QQQ"

EQUITY_USD = 32810.43
FREE_CASH_USD = 498.18
HAIRCUT = 1.00

META_SHARES = 0.0
META_AVG_COST = 0.0

DEFAULT_START = "2020-01-18"
DEFAULT_END = datetime.today().strftime("%Y-%m-%d")

ALLOW_FRACTIONAL = False
FRACTIONAL_DP = 3
MIN_TRADE_USD = 2.0
MAX_DAILY_CASH_USE_FRAC = 1.00

ALLOW_MARGIN_BUY = False
MAX_MANUAL_GROSS_LEVERAGE = 1.20

SIGMA_TARGET = 0.12
DD_WALLS = [
    (-0.35, 0.50),
    (-0.25, 0.80),
    (-0.15, 1.20),
]
DATA_UNSTABLE_MAX_LEV = 0.50

META_MANUAL = {
    # ADS: META 最大品質引擎。例：0.18 = ADS revenue YoY +18%。
    "ADS_REVENUE_GROWTH_YOY": np.nan,
    "FAMILY_APPS_OPERATING_MARGIN": np.nan,
    "REVENUE_GUIDANCE_SURPRISE": np.nan,

    # AI CapEx efficiency：花出去的 AI 資本支出，有沒有變成 ad revenue / engagement / margin。
    "AI_AD_EFFICIENCY_SCORE": 0.0,

    # Llama / AI_Agents / ReelsThreads：Llama / Meta AI / AI agents 是否提高平台黏著與商業化。
    "LLAMA_AI_AGENT_SCORE": 0.0,
    "REELS_THREADS_SCORE": 0.0,

    # FamilyApps / Ads / WhatsAppThreads 現金流韌性：Family Apps 廣告與社群現金流是否維持高品質。
    "FAMILY_APPS_FCF_SCORE": 0.0,
    "ADS_MONETIZATION_SCORE": 0.0,
    "WHATSAPP_THREADS_PLATFORM_SCORE": 0.0,

    # Debt / CapEx pressure：+1 = 壓力下降；-1 = 債務/CapEx/FCF 壓力升高。
    "AI_CAPEX_BURDEN_SCORE": 0.0,

    # Regulatory / safety / antitrust risk：+1 = 風險緩解；-1 = 風險擴大。
    "REGULATORY_SAFETY_RISK_SCORE": 0.0,
}

RISK_RULES = {
    "ENABLE": True,
    "MA_FAST": 50,
    "MA_SLOW": 200,
    "BUY_TREND_MODE": "BALANCED",
    "BUY_SCALE_STRONG": 1.00,
    "BUY_SCALE_RECOVERY": 0.55,
    "BUY_SCALE_NEUTRAL": 0.30,
    "BUY_SCALE_WEAK": 0.00,
    "NO_BUY_BELOW_MA200": False,

    "USE_ATR": True,
    "ATR_DAYS": 14,
    "DD_LOOKBACK": 120,
    "ADD_ENABLE": True,
    "ADD_DD": 0.15,
    "ADD_BUY_FRAC_OF_CASH": 0.25,
    "NO_BUY_IF_ATR_ABOVE": 0.055,
    "NO_BUY_IF_DD_BELOW": -0.40,

    # META 估值通常比 GPU/雲端再投資股更接近成熟科技股，PE/FCF 是重要輔助。
    "PE_ENABLE": True,
    "PE_SOURCE": "FORWARD",
    "PE_MISSING_SCALE": 1.00,
    "PE_CHEAP": 18.0,
    "PE_FAIR": 25.0,
    "PE_WARM": 32.0,
    "PE_EXPENSIVE": 42.0,
    "PE_HARD_BLOCK": 60.0,
    "PE_SCALE_CHEAP": 1.20,
    "PE_SCALE_FAIR": 1.00,
    "PE_SCALE_WARM": 0.70,
    "PE_SCALE_EXPENSIVE": 0.40,
    "PE_SCALE_VERY_EXPENSIVE": 0.15,
    "PE_HARD_BLOCK_ENABLE": False,

    "PEG_ENABLE": True,
    "PEG_GROWTH_SOURCE": "META_AI_ADS_ADJUSTED",
    "PEG_FALLBACK_SOURCE": "CAPPED_FORWARD_EPS",
    "MANUAL_EPS_GROWTH": 0.16,
    "PEG_MIN_GROWTH": 0.05,
    "PEG_MAX_GROWTH": 0.35,
    "PEG_UNKNOWN_FALLBACK_GROWTH": 0.12,
    "PEG_MIN_ADJUSTED_GROWTH": 0.06,
    "PEG_GROWTH_QUALITY_RULES": {
        "ACCELERATING": {"reliability": 0.88, "soft_upper": 0.32, "scale_bias": 1.05},
        "STRONG":       {"reliability": 0.76, "soft_upper": 0.25, "scale_bias": 1.00},
        "STABLE":       {"reliability": 0.60, "soft_upper": 0.18, "scale_bias": 1.00},
        "WEAK":         {"reliability": 0.35, "soft_upper": 0.12, "scale_bias": 0.75},
        "UNKNOWN":      {"reliability": 0.45, "soft_upper": 0.16, "scale_bias": 0.85},
    },
    "PEG_CHEAP": 1.00,
    "PEG_FAIR": 1.50,
    "PEG_WARM": 2.10,
    "PEG_EXPENSIVE": 2.80,
    "PEG_HARD_BLOCK": 3.60,
    "PEG_SCALE_CHEAP": 1.20,
    "PEG_SCALE_FAIR": 1.00,
    "PEG_SCALE_WARM": 0.70,
    "PEG_SCALE_EXPENSIVE": 0.40,
    "PEG_SCALE_VERY_EXPENSIVE": 0.15,
    "PEG_MISSING_SCALE": 1.00,
    "PEG_HARD_BLOCK_ENABLE": False,
    "VALUATION_COMBINE_MODE": "MIN",

    # META CapEx signal rules：CapEx 增加不必然是好，效率才是重點。
    "CAPEX_TREND_WINDOW": 4,
    "CAPEX_QOQ_STRONG": 0.05,
    "CAPEX_QOQ_WEAK": -0.08,
    "CAPEX_YOY_STRONG": 0.15,
    "CAPEX_YOY_WEAK": -0.05,
    "CAPEX_UP_SLOPE_REL": 0.03,
    "CAPEX_DOWN_SLOPE_REL": -0.03,

    "DRIVER_WEIGHTS": {
        "AI_Ad_Efficiency": 0.30,
        "Engagement_Reels": 0.20,
        "AI_CapEx_Burden": 0.15,
        "Llama_AI_Agents": 0.10,
        "Margin_FCF": 0.10,
        "Regulatory_Safety_Risk": 0.10,
        "Valuation_Macro": 0.05,
    },
    "DRIVER_SCALE_STRONG": 1.20,
    "DRIVER_SCALE_STABLE": 1.00,
    "DRIVER_SCALE_WEAK": 0.60,
    "DRIVER_SCALE_BAD": 0.25,

    "MACRO_HARD_BLOCK_ENABLE": True,
}

YF_TICKERS = {
    "HYG": "High Yield Credit ETF",
    "LQD": "Investment Grade Credit ETF",
    "^VIX": "VIX",
    "TLT": "Long Treasury ETF",
    "DX-Y.NYB": "DXY Dollar Index",
    "UUP": "Dollar ETF Fallback",
    "GLD": "Gold ETF",
    "SPY": "S&P 500 ETF",
    "QQQ": "Nasdaq 100 ETF",
    "XLK": "Technology ETF",
    "IYW": "US Technology ETF",
    "XLY": "Consumer Discretionary ETF",
}

DEFAULT_MACRO_WEIGHTS = {
    "Liquidity": 1.00,
    "Credit": 1.20,
    "Volatility": 1.00,
    "Growth": 0.70,
    "Rate": 0.80,
    "Geo": 0.50,
}
DEFAULT_MACRO_THRESHOLDS = {"VIX": 35.0, "Credit": 1.50, "Vol": 1.20, "MinFlags": 2}
DEFAULT_FFILL_LIMIT = 10
DEFAULT_LOOKBACK = 252
DEFAULT_DISLOC_THR = 1.80


def pretty(x: Any) -> str:
    return "NA" if pd.isna(x) else f"{float(x):+.2f}"


def pct_fmt(x: Any) -> str:
    return "NA" if pd.isna(x) else f"{float(x) * 100:.2f}%"


def usd_fmt(x: Any) -> str:
    return "NA" if pd.isna(x) else f"${float(x):,.2f}"


def fmt_usd_int(x: Any) -> str:
    return "NA" if pd.isna(x) else f"${float(x):,.0f}"


def _safe_float(x: Any) -> float:
    try:
        if x is None:
            return np.nan
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def clamp_score(x: Any, lo: float = -1.0, hi: float = 1.0) -> float:
    x = _safe_float(x)
    if pd.isna(x):
        return np.nan
    return float(np.clip(x, lo, hi))


def linear_slope_rel(series: Any) -> float:
    s = pd.Series(series).dropna()
    if len(s) < 2:
        return np.nan
    y = s.values.astype(float)
    x = np.arange(len(y))
    avg = np.nanmean(np.abs(y))
    if avg <= 0 or pd.isna(avg):
        return np.nan
    return float(np.polyfit(x, y, 1)[0] / avg)


def soft_saturate_growth(raw_growth: Any, reliability: float, soft_upper: float, min_growth: float) -> float:
    raw_growth = _safe_float(raw_growth)
    if pd.isna(raw_growth) or raw_growth <= 0:
        return np.nan
    reliability = 0.45 if pd.isna(reliability) or reliability <= 0 else float(reliability)
    soft_upper = 0.20 if pd.isna(soft_upper) or soft_upper <= 0 else float(soft_upper)
    effective_raw = raw_growth * reliability
    adjusted = soft_upper * (1.0 - np.exp(-effective_raw / max(soft_upper, 1e-9)))
    return float(max(adjusted, min_growth))


def shares_from_usd(d_usd: Any, px: Any) -> float:
    px = _safe_float(px)
    d_usd = _safe_float(d_usd)
    if pd.isna(px) or px <= 0 or pd.isna(d_usd) or d_usd <= 0:
        return np.nan
    sh_raw = d_usd / px
    if ALLOW_FRACTIONAL:
        sh = round(sh_raw, FRACTIONAL_DP)
        return sh if sh > 0 else np.nan
    sh = int(np.floor(sh_raw))
    return float(sh) if sh > 0 else np.nan


def safe_yf_close(ticker: str, start: str | None = None, end: str | None = None, interval: str = "1d", period: str | None = None) -> pd.Series:
    try:
        if period is not None:
            df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        else:
            df = yf.download(ticker, start=start, end=end, interval=interval, progress=False, auto_adjust=True)
        if df is None or df.empty:
            return pd.Series(dtype=float, name=ticker)
        if isinstance(df.columns, pd.MultiIndex):
            s = df["Close"].iloc[:, 0] if isinstance(df["Close"], pd.DataFrame) else df["Close"]
        else:
            if "Close" not in df.columns:
                return pd.Series(dtype=float, name=ticker)
            s = df["Close"]
        s = pd.Series(s).dropna().copy()
        s.name = ticker
        return s
    except Exception:
        return pd.Series(dtype=float, name=ticker)


def to_bday_ffill_limit(s: pd.Series, limit_days: int = 10) -> pd.Series:
    if s is None or s.empty:
        return s
    s = s.dropna()
    if s.empty:
        return s
    diffs = pd.Series(s.index).diff().dropna().dt.days
    med_gap = float(diffs.median()) if len(diffs) else 1.0
    lim = 90 if med_gap >= 20 else 25 if med_gap >= 5 else limit_days
    idx = pd.date_range(s.index.min(), s.index.max(), freq="B")
    return s.reindex(idx).ffill(limit=int(lim))


def rolling_z(s: pd.Series, lookback: int, minp: int = 60) -> pd.Series:
    if s is None or s.empty:
        return s
    mu = s.rolling(lookback, min_periods=minp).mean()
    sd = s.rolling(lookback, min_periods=minp).std()
    z = (s - mu) / sd
    z = z.where(sd > 1e-6)
    if len(z) and pd.isna(z.iloc[-1]):
        last_valid = z.dropna()
        if not last_valid.empty:
            z.iloc[-1] = last_valid.iloc[-1]
    return z.clip(-5, 5)


def _first_existing_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns and df[c].dropna().shape[0] > 30:
            return c
    return None


def _z_or_nan(s: pd.Series | None, lookback: int) -> pd.Series:
    if s is None or len(pd.Series(s).dropna()) < 80:
        return pd.Series(np.nan, index=s.index if s is not None else None)
    return rolling_z(pd.Series(s), lookback, minp=60)


def classify_regime(latest: Dict[str, float]) -> str:
    L = latest.get("Liquidity", np.nan)
    C = latest.get("Credit", np.nan)
    V = latest.get("Volatility", np.nan)
    G = latest.get("Growth", np.nan)
    R = latest.get("Rate", np.nan)
    cov = latest.get("Coverage", 0.0)
    if cov < 0.6:
        return "DATA-UNSTABLE"
    if (C >= 1.5) and (V >= 1.2):
        return "CRISIS"
    if (C >= 0.8) or (V >= 0.9):
        return "RISK-OFF"
    if (R >= 0.8) and (L <= 0.3):
        return "LATE-CYCLE"
    if (L >= 0.4) and (G >= 0.2) and (C <= 0.3) and (V <= 0.3):
        return "RISK-ON"
    return "NEUTRAL"


def decision_limits(regime: str, crisis_on: bool) -> Dict[str, Any]:
    limits = {"max_leverage": 0.80, "notes": []}
    if regime == "DATA-UNSTABLE":
        limits["max_leverage"] = DATA_UNSTABLE_MAX_LEV
        limits["notes"].append("DATA-UNSTABLE：資料不足，只當 advisory")
    elif crisis_on or regime == "CRISIS":
        limits["max_leverage"] = 0.00
        limits["notes"].append("CRISIS：禁止買進")
    elif regime == "RISK-OFF":
        limits["max_leverage"] = 0.50
        limits["notes"].append("RISK-OFF：禁止追價")
    elif regime == "LATE-CYCLE":
        limits["max_leverage"] = 0.70
        limits["notes"].append("LATE-CYCLE：控制高估值風險")
    elif regime == "RISK-ON":
        limits["max_leverage"] = 1.00
        limits["notes"].append("RISK-ON：允許正常買進")
    else:
        limits["notes"].append("NEUTRAL：正常但不激進")
    return limits


def build_macro_dashboard(start: str, end: str, lookback: int, weights: Dict[str, float], thresholds: Dict[str, float], disloc_thr: float = 1.8, ffill_limit: int = 10) -> Dict[str, Any] | None:
    yfs = {t: safe_yf_close(t, start=start, end=end) for t in YF_TICKERS}
    series = [to_bday_ffill_limit(s, limit_days=ffill_limit) for s in yfs.values() if s is not None and not s.empty]
    if not series:
        return None
    df = pd.concat(series, axis=1).sort_index().ffill(limit=ffill_limit)
    dollar_col = _first_existing_col(df, ["DX-Y.NYB", "UUP"])
    hyg_col = _first_existing_col(df, ["HYG"])
    lqd_col = _first_existing_col(df, ["LQD"])
    vix_col = _first_existing_col(df, ["^VIX"])
    tlt_col = _first_existing_col(df, ["TLT"])
    gld_col = _first_existing_col(df, ["GLD"])
    spy_col = _first_existing_col(df, ["QQQ", "XLK", "IYW", "SPY", "XLY"])
    ret21 = df.pct_change(21)
    ret63 = df.pct_change(63)
    ret1 = df.pct_change()
    Z = pd.DataFrame(index=df.index)

    if hyg_col and lqd_col:
        credit_ratio = (df[hyg_col] / df[lqd_col]).replace([np.inf, -np.inf], np.nan)
        Z["z_credit_ratio_21"] = _z_or_nan(credit_ratio.pct_change(21), lookback)
        Credit = -1.0 * Z["z_credit_ratio_21"]
        Growth_credit = Z["z_credit_ratio_21"]
    else:
        Credit = pd.Series(np.nan, index=df.index)
        Growth_credit = pd.Series(np.nan, index=df.index)

    if vix_col:
        Z["z_vix"] = _z_or_nan(df[vix_col], lookback)
        Volatility = Z["z_vix"]
        vix_latest = _safe_float(df[vix_col].dropna().iloc[-1]) if df[vix_col].dropna().shape[0] else np.nan
    else:
        Volatility = pd.Series(np.nan, index=df.index)
        vix_latest = np.nan

    Z["z_tlt_21"] = _z_or_nan(ret21[tlt_col], lookback) if tlt_col else np.nan
    Z["z_dollar_21"] = _z_or_nan(ret21[dollar_col], lookback) if dollar_col else np.nan
    Liquidity = 0.6 * pd.Series(Z["z_tlt_21"], index=df.index).fillna(0) - 0.6 * pd.Series(Z["z_dollar_21"], index=df.index).fillna(0)
    Rate = -0.8 * pd.Series(Z["z_tlt_21"], index=df.index).fillna(0) + 0.4 * pd.Series(Z["z_dollar_21"], index=df.index).fillna(0)
    Z["z_gld_21"] = _z_or_nan(ret21[gld_col], lookback) if gld_col else np.nan
    Geo = 0.45 * pd.Series(Z["z_gld_21"], index=df.index).fillna(0) + 0.35 * pd.Series(Z["z_dollar_21"], index=df.index).fillna(0) + 0.20 * Volatility.fillna(0)

    if spy_col:
        Z["z_spy_63"] = _z_or_nan(ret63[spy_col], lookback)
        Growth = 0.65 * Growth_credit.fillna(0) + 0.35 * Z["z_spy_63"].fillna(0)
    else:
        Growth = Growth_credit

    shock_parts = []
    for col in [hyg_col, lqd_col, vix_col, tlt_col, dollar_col, gld_col, spy_col]:
        if col and col in ret1.columns:
            shock_parts.append(_z_or_nan(ret1[col].abs(), lookback).fillna(0))
    Dislocation = sum(shock_parts) / len(shock_parts) if shock_parts else pd.Series(np.nan, index=df.index)

    factors = pd.DataFrame({"Liquidity": Liquidity, "Credit": Credit, "Volatility": Volatility, "Growth": Growth, "Rate": Rate, "Geo": Geo, "Dislocation": Dislocation}, index=df.index)
    cols = ["Liquidity", "Credit", "Volatility", "Growth", "Rate", "Geo"]
    W = pd.Series(weights)
    avail = factors[cols].notna().astype(float)
    w_eff = avail.mul(W[cols], axis=1)
    w_norm = w_eff.div(w_eff.sum(axis=1).replace(0, np.nan), axis=0)
    risk_components = pd.DataFrame({"Liquidity": -factors["Liquidity"], "Credit": factors["Credit"], "Volatility": factors["Volatility"], "Growth": -factors["Growth"], "Rate": factors["Rate"], "Geo": factors["Geo"]}, index=factors.index)
    factors["TotalScore"] = (risk_components[cols] * w_norm).sum(axis=1, skipna=True)
    factors["Coverage"] = avail.sum(axis=1) / len(cols)
    latest = factors.dropna(how="all").iloc[-1].to_dict()
    regime = classify_regime(latest)
    flags = {
        "VIX > threshold": (not pd.isna(vix_latest)) and (vix_latest > thresholds["VIX"]),
        "CreditStress > threshold": (not pd.isna(latest.get("Credit", np.nan))) and (latest["Credit"] > thresholds["Credit"]),
        "VolScore > threshold": (not pd.isna(latest.get("Volatility", np.nan))) and (latest["Volatility"] > thresholds["Vol"]),
        "Dislocation > thr": (not pd.isna(latest.get("Dislocation", np.nan))) and (latest["Dislocation"] > disloc_thr),
    }
    crisis_on = False
    if regime != "DATA-UNSTABLE":
        crisis_on = (sum(bool(v) for k, v in flags.items() if k != "Dislocation > thr") >= thresholds["MinFlags"]) or bool(flags["Dislocation > thr"])
    return {"raw": df, "Z": Z, "factors": factors, "latest": latest, "regime": regime, "crisis_flags": flags, "crisis_on": crisis_on, "limits": decision_limits(regime, crisis_on), "disloc_thr": disloc_thr, "vix_latest": float(vix_latest) if not pd.isna(vix_latest) else np.nan}


def download_ohlc(ticker: str, end: str, days: int = 700) -> pd.DataFrame:
    end_dt = pd.to_datetime(end)
    start_dt = end_dt - pd.Timedelta(days=days * 2)
    df = yf.download(ticker, start=start_dt.strftime("%Y-%m-%d"), end=(end_dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError(f"{ticker} price download failed.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(how="all")


def classify_ma_trend(last_close: float, ma_fast: float, ma_slow: float, rules: Dict[str, Any]) -> Dict[str, Any]:
    above_fast = last_close > ma_fast
    above_slow = last_close > ma_slow
    fast_above_slow = ma_fast > ma_slow
    mode = str(rules.get("BUY_TREND_MODE", "BALANCED")).upper()
    if above_fast and fast_above_slow:
        trend_state, trend_scale = "STRONG", float(rules.get("BUY_SCALE_STRONG", 1.0))
    elif above_fast and not fast_above_slow:
        trend_state, trend_scale = "RECOVERY", float(rules.get("BUY_SCALE_RECOVERY", 0.5))
    elif above_slow and not above_fast:
        trend_state, trend_scale = "WEAK_PULLBACK", float(rules.get("BUY_SCALE_NEUTRAL", 0.3))
    elif last_close > min(ma_fast, ma_slow):
        trend_state, trend_scale = "NEUTRAL", float(rules.get("BUY_SCALE_NEUTRAL", 0.3))
    else:
        trend_state, trend_scale = "WEAK", float(rules.get("BUY_SCALE_WEAK", 0.0))
    if mode == "STRICT":
        trend_scale = float(rules.get("BUY_SCALE_STRONG", 1.0)) if trend_state == "STRONG" else 0.0
    elif mode == "LOOSE":
        if above_fast:
            trend_scale = max(trend_scale, float(rules.get("BUY_SCALE_RECOVERY", 0.5)))
        elif above_slow:
            trend_scale = max(trend_scale, float(rules.get("BUY_SCALE_NEUTRAL", 0.3)))
    if rules.get("NO_BUY_BELOW_MA200", False) and not above_slow:
        trend_scale = 0.0
    return {"ma_fast": float(ma_fast), "ma_slow": float(ma_slow), "above_ma_fast": bool(above_fast), "above_ma_slow": bool(above_slow), "ma_fast_above_ma_slow": bool(fast_above_slow), "trend_state": trend_state, "trend_scale": float(trend_scale), "trend_ok": trend_scale > 0}


def compute_stock_risk(ticker: str, end: str, rules: Dict[str, Any], avg_cost: float | None = None) -> Dict[str, Any]:
    df = download_ohlc(ticker, end=end, days=700)
    close, high, low = df["Close"].dropna(), df["High"].dropna(), df["Low"].dropna()
    ma_fast_n, ma_slow_n = int(rules.get("MA_FAST", 50)), int(rules.get("MA_SLOW", 200))
    atr_n, dd_lb = int(rules.get("ATR_DAYS", 14)), int(rules.get("DD_LOOKBACK", 120))
    last_close = float(close.iloc[-1])
    ma_fast = float(close.rolling(ma_fast_n).mean().iloc[-1])
    ma_slow = float(close.rolling(ma_slow_n).mean().iloc[-1])
    trend_pack = classify_ma_trend(last_close, ma_fast, ma_slow, rules)
    peak_120 = float(close.rolling(dd_lb, min_periods=min(60, dd_lb)).max().iloc[-1])
    dd_120 = last_close / peak_120 - 1.0
    prev_close = close.shift(1)
    tr = pd.concat([(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr_last = float(tr.rolling(atr_n, min_periods=min(atr_n, 10)).mean().iloc[-1])
    ret = close.pct_change().dropna()
    out = {"df": df, "close": close, "ret": ret, "last_price": last_close, "peak_120": peak_120, "dd_120": float(dd_120), "atr": atr_last, "atr_pct": float(atr_last / last_close), "sigma_60": float(ret.tail(60).std(ddof=1) * np.sqrt(252)), "sigma_120": float(ret.tail(120).std(ddof=1) * np.sqrt(252)), "pnl_pct": np.nan}
    if avg_cost is not None and avg_cost > 0:
        out["pnl_pct"] = float(last_close / avg_cost - 1.0)
    out.update(trend_pack)
    return out


def fetch_fundamentals(ticker: str, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    out = {"trailing_pe": np.nan, "forward_pe": np.nan, "trailing_eps": np.nan, "forward_eps": np.nan, "gross_margin": np.nan, "operating_margin": np.nan, "fcf_margin": np.nan, "revenue_growth": np.nan, "earnings_growth": np.nan, "total_ai_capex_burden": np.nan, "free_cashflow": np.nan, "source_ok": False, "error": ""}
    try:
        info = yf.Ticker(ticker).info or {}
        out.update({
            "trailing_pe": _safe_float(info.get("trailingPE", np.nan)),
            "forward_pe": _safe_float(info.get("forwardPE", np.nan)),
            "trailing_eps": _safe_float(info.get("trailingEps", np.nan)),
            "forward_eps": _safe_float(info.get("forwardEps", np.nan)),
            "gross_margin": _safe_float(info.get("grossMargins", np.nan)),
            "operating_margin": _safe_float(info.get("operatingMargins", np.nan)),
            "revenue_growth": _safe_float(info.get("revenueGrowth", np.nan)),
            "earnings_growth": _safe_float(info.get("earningsGrowth", np.nan)),
            "total_ai_capex_burden": _safe_float(info.get("totalDebt", np.nan)),
            "free_cashflow": _safe_float(info.get("freeCashflow", np.nan)),
            "source_ok": True,
        })
        rev = _safe_float(info.get("totalRevenue", np.nan))
        if not pd.isna(out["free_cashflow"]) and not pd.isna(rev) and rev > 0:
            out["fcf_margin"] = out["free_cashflow"] / rev
    except Exception as e:
        out["error"] = str(e)
    if overrides:
        key_map = {
            "forward_pe": "forward_pe", "trailing_pe": "trailing_pe", "forward_eps": "forward_eps", "trailing_eps": "trailing_eps",
            "gross_margin": "gross_margin", "operating_margin": "operating_margin", "fcf_margin": "fcf_margin",
        }
        for src, dst in key_map.items():
            v = _safe_float(overrides.get(src, np.nan))
            if not pd.isna(v):
                # UI passes margins as decimal already.
                out[dst] = v
    return out


def compute_pe_pack(ticker: str, price: float, rules: Dict[str, Any], overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    if not rules.get("PE_ENABLE", True):
        return {"pe_enabled": False, "selected_pe": np.nan, "pe_state": "DISABLED", "pe_scale": 1.0, "pe_block": False}
    f = fetch_fundamentals(ticker, overrides=overrides)
    forward_pe, trailing_pe = f["forward_pe"], f["trailing_pe"]
    forward_eps, trailing_eps = f["forward_eps"], f["trailing_eps"]
    if pd.isna(forward_pe) and not pd.isna(forward_eps) and forward_eps > 0:
        forward_pe = price / forward_eps
    if pd.isna(trailing_pe) and not pd.isna(trailing_eps) and trailing_eps > 0:
        trailing_pe = price / trailing_eps
    source = str(rules.get("PE_SOURCE", "FORWARD")).upper()
    if source == "TRAILING":
        selected_pe = trailing_pe if not pd.isna(trailing_pe) else forward_pe
    elif source == "BLENDED":
        selected_pe = 0.65 * forward_pe + 0.35 * trailing_pe if not pd.isna(forward_pe) and not pd.isna(trailing_pe) else forward_pe if not pd.isna(forward_pe) else trailing_pe
    elif source == "CONSERVATIVE":
        vals = [x for x in [forward_pe, trailing_pe] if not pd.isna(x)]
        selected_pe = max(vals) if vals else np.nan
    else:
        selected_pe = forward_pe if not pd.isna(forward_pe) else trailing_pe
    if pd.isna(selected_pe) or selected_pe <= 0:
        return {"pe_enabled": True, "pe_source": source, "selected_pe": np.nan, "forward_pe": forward_pe, "trailing_pe": trailing_pe, "forward_eps": forward_eps, "trailing_eps": trailing_eps, "pe_state": "PE_DATA_MISSING", "pe_scale": float(rules.get("PE_MISSING_SCALE", 1.0)), "pe_block": False, "pe_note": "PE missing"}
    cheap, fair, warm, exp, hard = [float(rules[k]) for k in ["PE_CHEAP", "PE_FAIR", "PE_WARM", "PE_EXPENSIVE", "PE_HARD_BLOCK"]]
    pe_block = False
    if selected_pe <= cheap:
        state, scale = "CHEAP", rules["PE_SCALE_CHEAP"]
    elif selected_pe <= fair:
        state, scale = "FAIR", rules["PE_SCALE_FAIR"]
    elif selected_pe <= warm:
        state, scale = "WARM", rules["PE_SCALE_WARM"]
    elif selected_pe <= exp:
        state, scale = "EXPENSIVE", rules["PE_SCALE_EXPENSIVE"]
    elif selected_pe <= hard:
        state, scale = "VERY_EXPENSIVE", rules["PE_SCALE_VERY_EXPENSIVE"]
    else:
        state = "EXTREME"
        scale = 0.0 if rules.get("PE_HARD_BLOCK_ENABLE", False) else rules["PE_SCALE_VERY_EXPENSIVE"]
        pe_block = bool(rules.get("PE_HARD_BLOCK_ENABLE", False))
    return {"pe_enabled": True, "pe_source": source, "selected_pe": float(selected_pe), "forward_pe": forward_pe, "trailing_pe": trailing_pe, "forward_eps": forward_eps, "trailing_eps": trailing_eps, "pe_state": state, "pe_scale": float(scale), "pe_block": pe_block, "pe_note": f"{source} PE selected"}


def normalize_name(x: Any) -> str:
    return str(x).strip().lower().replace("_", " ").replace("-", " ")


def find_row_by_candidates(df: pd.DataFrame, candidates: list[str]) -> Any:
    if df is None or df.empty:
        return None
    norm_map = {normalize_name(idx): idx for idx in df.index}
    for c in [normalize_name(x) for x in candidates]:
        if c in norm_map:
            return norm_map[c]
    for c in [normalize_name(x) for x in candidates]:
        for n, raw in norm_map.items():
            if c in n or n in c:
                return raw
    return None


def extract_capex_from_cashflow(ticker: str = CORE_TICKER) -> Tuple[pd.Series, str]:
    tk = yf.Ticker(ticker)
    try:
        qcf = tk.quarterly_cashflow
    except Exception:
        qcf = pd.DataFrame()
    try:
        acf = tk.cashflow
    except Exception:
        acf = pd.DataFrame()
    capex_candidates = ["Capital Expenditure", "Capital Expenditures", "Capital Spending", "Purchase Of PPE", "Purchase of Property Plant And Equipment", "Investments In Property Plant And Equipment"]
    cfo_candidates = ["Operating Cash Flow", "Total Cash From Operating Activities", "Cash Flow From Continuing Operating Activities"]
    fcf_candidates = ["Free Cash Flow", "FreeCashFlow"]
    capex_series = pd.Series(dtype=float)
    source = "NONE"
    if qcf is not None and not qcf.empty:
        capex_row = find_row_by_candidates(qcf, capex_candidates)
        if capex_row is not None:
            raw = qcf.loc[capex_row].copy(); raw.index = pd.to_datetime(raw.index)
            capex_series = raw.sort_index().astype(float).abs(); source = f"quarterly_cashflow:{capex_row}"
        if capex_series.empty:
            cfo_row, fcf_row = find_row_by_candidates(qcf, cfo_candidates), find_row_by_candidates(qcf, fcf_candidates)
            if cfo_row is not None and fcf_row is not None:
                proxy = qcf.loc[cfo_row].copy() - qcf.loc[fcf_row].copy(); proxy.index = pd.to_datetime(proxy.index)
                capex_series = proxy.sort_index().astype(float).abs(); source = f"quarterly_proxy:{cfo_row}-{fcf_row}"
    if capex_series.empty and acf is not None and not acf.empty:
        capex_row = find_row_by_candidates(acf, capex_candidates)
        if capex_row is not None:
            raw = acf.loc[capex_row].copy(); raw.index = pd.to_datetime(raw.index)
            capex_series = raw.sort_index().astype(float).abs(); source = f"annual_cashflow:{capex_row}"
    capex_series = capex_series.dropna(); capex_series = capex_series[capex_series > 0]
    return capex_series, source


def compute_capex_signal(capex_series: pd.Series, manual: Dict[str, Any], rules: Dict[str, Any]) -> Dict[str, Any]:
    if capex_series is None or len(capex_series.dropna()) < 2:
        raw_quality, score, qoq, yoy, trend, slope_rel, ttm_latest, table = "UNKNOWN", np.nan, np.nan, np.nan, "UNKNOWN", np.nan, np.nan, pd.DataFrame()
    else:
        s = capex_series.dropna().sort_index(); s = s[s > 0]
        latest, prev = _safe_float(s.iloc[-1]), _safe_float(s.iloc[-2])
        qoq = latest / prev - 1.0 if not pd.isna(prev) and prev > 0 else np.nan
        recent = s.tail(min(int(rules.get("CAPEX_TREND_WINDOW", 4)), len(s)))
        slope_rel = linear_slope_rel(recent) if len(recent) >= 3 else np.nan
        if pd.isna(slope_rel): trend = "UNKNOWN"
        elif slope_rel >= float(rules.get("CAPEX_UP_SLOPE_REL", 0.03)): trend = "UP"
        elif slope_rel <= float(rules.get("CAPEX_DOWN_SLOPE_REL", -0.03)): trend = "DOWN"
        else: trend = "FLAT"
        ttm = s.rolling(4).sum().dropna()
        ttm_latest = _safe_float(ttm.iloc[-1]) if len(ttm) else np.nan
        yoy = _safe_float(ttm.iloc[-1] / ttm.iloc[-5] - 1.0) if len(ttm) >= 5 else np.nan
        parts = []
        if not pd.isna(qoq): parts.append((1.0 if qoq >= rules["CAPEX_QOQ_STRONG"] else -1.0 if qoq <= rules["CAPEX_QOQ_WEAK"] else 0.0, 0.35))
        if trend == "UP": parts.append((1.0, 0.30))
        elif trend == "DOWN": parts.append((-1.0, 0.30))
        elif trend == "FLAT": parts.append((0.0, 0.30))
        if not pd.isna(yoy): parts.append((1.0 if yoy >= rules["CAPEX_YOY_STRONG"] else -1.0 if yoy <= rules["CAPEX_YOY_WEAK"] else 0.0, 0.20))
        eff = clamp_score(manual.get("AI_AD_EFFICIENCY_SCORE", 0.0))
        if pd.isna(eff): eff = 0.0
        # CapEx 本身只佔部分，效率才是 META 關鍵。
        parts.append((eff, 0.35))
        score = sum(x * w for x, w in parts) / sum(w for _, w in parts) if parts else np.nan
        if pd.isna(score): raw_quality = "UNKNOWN"
        elif score >= 0.55: raw_quality = "ACCELERATING"
        elif score >= 0.25: raw_quality = "STRONG"
        elif score <= -0.35: raw_quality = "WEAK"
        else: raw_quality = "STABLE"
        table = pd.DataFrame({"capex": s})
        if len(ttm): table["capex_ttm"] = ttm
    return {"quality": raw_quality, "score": score, "qoq": qoq, "yoy": yoy, "trend": trend, "slope_rel": slope_rel, "ttm_latest": ttm_latest, "table": table, "note": f"META AI CapEx burden/efficiency score={pretty(score)}, quality={raw_quality}"}


def score_ads(manual: Dict[str, Any]) -> Tuple[float, str]:
    yoy, margin, surprise = _safe_float(manual.get("ADS_REVENUE_GROWTH_YOY", np.nan)), _safe_float(manual.get("FAMILY_APPS_OPERATING_MARGIN", np.nan)), _safe_float(manual.get("REVENUE_GUIDANCE_SURPRISE", np.nan))
    parts = []
    if not pd.isna(yoy): parts.append((1.0 if yoy >= 0.18 else 0.5 if yoy >= 0.10 else 0.0 if yoy >= 0.04 else -0.7, 0.45))
    if not pd.isna(margin): parts.append((1.0 if margin >= 0.44 else 0.5 if margin >= 0.38 else 0.0 if margin >= 0.30 else -0.7, 0.30))
    if not pd.isna(surprise): parts.append((1.0 if surprise >= 0.05 else 0.2 if surprise >= 0.0 else -0.3 if surprise >= -0.03 else -1.0, 0.25))
    if not parts: return 0.0, "No manual Ads/Family Apps input; neutral."
    score = sum(s * w for s, w in parts) / sum(w for _, w in parts)
    return clamp_score(score), f"Ads/Family Apps score from ads growth={pct_fmt(yoy)}, family apps margin={pct_fmt(margin)}, guidance surprise={pct_fmt(surprise)}"


def score_margin_fcf(fundamentals: Dict[str, Any], manual: Dict[str, Any]) -> Tuple[float, str]:
    gm, om, fcfm = fundamentals.get("gross_margin", np.nan), fundamentals.get("operating_margin", np.nan), fundamentals.get("fcf_margin", np.nan)
    parts = []
    if not pd.isna(om): parts.append((1.0 if om >= 0.38 else 0.5 if om >= 0.30 else 0.0 if om >= 0.22 else -0.7, 0.50))
    if not pd.isna(fcfm): parts.append((1.0 if fcfm >= 0.28 else 0.5 if fcfm >= 0.20 else 0.0 if fcfm >= 0.12 else -0.7, 0.35))
    family_apps = clamp_score(manual.get("FAMILY_APPS_FCF_SCORE", 0.0)); family_apps = 0.0 if pd.isna(family_apps) else family_apps
    parts.append((family_apps, 0.15))
    score = sum(s * w for s, w in parts) / sum(w for _, w in parts)
    return clamp_score(score), f"Margin/FCF score from OM={pct_fmt(om)}, FCF margin={pct_fmt(fcfm)}"


def combine_valuation_scale(pe_scale: float, peg_scale: float, rules: Dict[str, Any]) -> float:
    mode = str(rules.get("VALUATION_COMBINE_MODE", "MIN")).upper()
    pe_scale, peg_scale = float(pe_scale), float(peg_scale)
    if mode == "PRODUCT": return pe_scale * peg_scale
    if mode == "AVERAGE": return (pe_scale + peg_scale) / 2.0
    return min(pe_scale, peg_scale)


def compute_ai_adjusted_growth(raw_forward_eps_growth: float, capex_signal: Dict[str, Any], manual: Dict[str, Any], rules: Dict[str, Any]) -> Dict[str, Any]:
    ads_score, _ = score_ads(manual)
    quality = capex_signal.get("quality", "UNKNOWN")
    if ads_score >= 0.70 and quality in ["STRONG", "ACCELERATING"]: quality = "ACCELERATING"
    elif ads_score >= 0.45 and quality in ["UNKNOWN", "STABLE"]: quality = "STRONG"
    elif ads_score <= -0.45: quality = "WEAK"
    qr = rules["PEG_GROWTH_QUALITY_RULES"].get(quality, rules["PEG_GROWTH_QUALITY_RULES"]["UNKNOWN"])
    if pd.isna(raw_forward_eps_growth) or raw_forward_eps_growth <= 0:
        adjusted = float(rules.get("PEG_UNKNOWN_FALLBACK_GROWTH", 0.16))
        note = "Raw forward EPS growth missing; fallback growth used"
    else:
        adjusted = soft_saturate_growth(raw_forward_eps_growth, qr["reliability"], qr["soft_upper"], rules["PEG_MIN_ADJUSTED_GROWTH"])
        note = f"META AI ads-adjusted growth by quality={quality}"
    return {"adjusted_growth_rate": adjusted, "growth_quality": quality, "growth_reliability": qr["reliability"], "growth_soft_upper": qr["soft_upper"], "growth_scale_bias": qr["scale_bias"], "growth_note": note}


def _cap_growth_for_peg(growth_rate: float, rules: Dict[str, Any]) -> float:
    if pd.isna(growth_rate): return np.nan
    if growth_rate < rules["PEG_MIN_GROWTH"]: return np.nan
    return float(np.clip(growth_rate, rules["PEG_MIN_GROWTH"], rules["PEG_MAX_GROWTH"]))


def compute_peg_pack(ticker: str, pe_pack: Dict[str, Any], capex_signal: Dict[str, Any], manual: Dict[str, Any], rules: Dict[str, Any], overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    if not rules.get("PEG_ENABLE", True):
        return {"peg_enabled": False, "peg": np.nan, "peg_state": "DISABLED", "peg_scale": 1.0, "peg_block": False}
    selected_pe = _safe_float(pe_pack.get("selected_pe", np.nan))
    forward_eps, trailing_eps = _safe_float(pe_pack.get("forward_eps", np.nan)), _safe_float(pe_pack.get("trailing_eps", np.nan))
    fundamentals = fetch_fundamentals(ticker, overrides=overrides)
    yf_eg, manual_growth = fundamentals.get("earnings_growth", np.nan), _safe_float(rules.get("MANUAL_EPS_GROWTH", np.nan))
    raw_forward_eps_growth = forward_eps / trailing_eps - 1.0 if not pd.isna(forward_eps) and not pd.isna(trailing_eps) and trailing_eps > 0 else np.nan
    source = str(rules.get("PEG_GROWTH_SOURCE", "META_AI_ADS_ADJUSTED")).upper()
    growth_scale_bias, growth_quality, growth_note = 1.0, capex_signal.get("quality", "UNKNOWN"), ""
    if source == "META_AI_ADS_ADJUSTED":
        raw_growth_rate = raw_forward_eps_growth
        adj = compute_ai_adjusted_growth(raw_forward_eps_growth, capex_signal, manual, rules)
        used_growth_rate = adj["adjusted_growth_rate"]
        growth_quality, growth_scale_bias, growth_note = adj["growth_quality"], adj["growth_scale_bias"], adj["growth_note"]
        chosen_source = "META_AI_ADS_ADJUSTED"
    elif source == "MANUAL":
        raw_growth_rate = manual_growth; used_growth_rate = _cap_growth_for_peg(manual_growth, rules); chosen_source = "MANUAL"; growth_note = "Manual EPS growth"
    elif source == "YF_EARNINGS_GROWTH":
        raw_growth_rate = yf_eg; used_growth_rate = _cap_growth_for_peg(yf_eg, rules); chosen_source = "YF_EARNINGS_GROWTH"; growth_note = "YFinance earningsGrowth"
    elif source == "BLENDED":
        candidates = [_cap_growth_for_peg(x, rules) for x in [raw_forward_eps_growth, yf_eg, manual_growth]]
        candidates = [x for x in candidates if not pd.isna(x)]
        used_growth_rate = float(np.mean(candidates)) if candidates else np.nan
        raw_growth_rate = float(np.nanmean([raw_forward_eps_growth, yf_eg, manual_growth])); chosen_source = "BLENDED"; growth_note = "Blended capped growth"
    else:
        raw_growth_rate = raw_forward_eps_growth; used_growth_rate = _cap_growth_for_peg(raw_forward_eps_growth, rules); chosen_source = "CAPPED_FORWARD_EPS"; growth_note = "Capped forward EPS growth"
    if pd.isna(used_growth_rate) or used_growth_rate <= 0:
        used_growth_rate = float(rules.get("PEG_UNKNOWN_FALLBACK_GROWTH", 0.16)); chosen_source = "UNKNOWN_FALLBACK"
    if pd.isna(selected_pe) or selected_pe <= 0:
        return {"peg_enabled": True, "peg": np.nan, "raw_growth_rate": raw_growth_rate, "used_growth_rate": used_growth_rate, "raw_growth_pct": raw_growth_rate * 100 if not pd.isna(raw_growth_rate) else np.nan, "used_growth_pct": used_growth_rate * 100 if not pd.isna(used_growth_rate) else np.nan, "growth_source": chosen_source, "growth_quality": growth_quality, "peg_state": "PE_MISSING", "peg_scale": rules["PEG_MISSING_SCALE"], "peg_block": False, "peg_note": "Cannot compute PEG because PE is missing"}
    peg = selected_pe / (used_growth_rate * 100.0)
    cheap, fair, warm, exp, hard = [float(rules[k]) for k in ["PEG_CHEAP", "PEG_FAIR", "PEG_WARM", "PEG_EXPENSIVE", "PEG_HARD_BLOCK"]]
    peg_block = False
    if peg <= cheap: state, scale = "CHEAP", rules["PEG_SCALE_CHEAP"]
    elif peg <= fair: state, scale = "FAIR", rules["PEG_SCALE_FAIR"]
    elif peg <= warm: state, scale = "WARM", rules["PEG_SCALE_WARM"]
    elif peg <= exp: state, scale = "EXPENSIVE", rules["PEG_SCALE_EXPENSIVE"]
    elif peg <= hard: state, scale = "VERY_EXPENSIVE", rules["PEG_SCALE_VERY_EXPENSIVE"]
    else:
        state = "EXTREME"; scale = 0.0 if rules.get("PEG_HARD_BLOCK_ENABLE", False) else rules["PEG_SCALE_VERY_EXPENSIVE"]; peg_block = bool(rules.get("PEG_HARD_BLOCK_ENABLE", False))
    scale = float(scale) * float(growth_scale_bias)
    return {"peg_enabled": True, "peg": float(peg), "raw_growth_rate": raw_growth_rate, "used_growth_rate": float(used_growth_rate), "raw_growth_pct": raw_growth_rate * 100 if not pd.isna(raw_growth_rate) else np.nan, "used_growth_pct": float(used_growth_rate * 100), "forward_eps_growth": raw_forward_eps_growth, "yf_earnings_growth": yf_eg, "manual_growth": manual_growth, "growth_source": chosen_source, "growth_quality": growth_quality, "growth_scale_bias": growth_scale_bias, "peg_state": state, "peg_scale": float(scale), "peg_block": peg_block, "peg_note": f"{growth_note}; PEG = PE / adjusted growth%"}


def compute_driver_score(capex_signal: Dict[str, Any], pe_pack: Dict[str, Any], peg_pack: Dict[str, Any], res_macro: Dict[str, Any], fundamentals: Dict[str, Any], manual: Dict[str, Any], rules: Dict[str, Any]) -> Dict[str, Any]:
    ads_score, ads_note = score_ads(manual)
    capex_score = capex_signal.get("score", np.nan); capex_score = 0.0 if pd.isna(capex_score) else capex_score
    ai_ad_eff = clamp_score(0.70 * clamp_score(manual.get("AI_AD_EFFICIENCY_SCORE", 0.0)) + 0.30 * ads_score)
    engagement = np.nanmean([clamp_score(manual.get("REELS_THREADS_SCORE", 0.0)), clamp_score(manual.get("WHATSAPP_THREADS_PLATFORM_SCORE", 0.0)), clamp_score(manual.get("ADS_MONETIZATION_SCORE", 0.0))]); engagement = clamp_score(engagement)
    ai_capex_burden = clamp_score(0.65 * clamp_score(manual.get("AI_CAPEX_BURDEN_SCORE", 0.0)) + 0.35 * capex_score); ai_capex_burden = 0.0 if pd.isna(ai_capex_burden) else ai_capex_burden
    llama = np.nanmean([clamp_score(manual.get("LLAMA_AI_AGENT_SCORE", 0.0)), clamp_score(manual.get("FAMILY_APPS_FCF_SCORE", 0.0))]); llama = clamp_score(llama)
    margin_score, margin_note = score_margin_fcf(fundamentals, manual)
    regulatory = clamp_score(manual.get("REGULATORY_SAFETY_RISK_SCORE", 0.0)); regulatory = 0.0 if pd.isna(regulatory) else regulatory
    valuation_scale = combine_valuation_scale(pe_pack.get("pe_scale", 1.0), peg_pack.get("peg_scale", 1.0), rules)
    valuation_score = clamp_score((valuation_scale - 0.60) / 0.60)
    macro_risk = _safe_float(res_macro.get("latest", {}).get("TotalScore", np.nan)) if res_macro else np.nan
    macro_score = 0.0 if pd.isna(macro_risk) else clamp_score(-macro_risk / 1.5)
    valuation_macro = clamp_score(0.60 * valuation_score + 0.40 * macro_score)
    scores = {"AI_Ad_Efficiency": ai_ad_eff, "Engagement_Reels": engagement, "AI_CapEx_Burden": ai_capex_burden, "Llama_AI_Agents": llama, "Margin_FCF": margin_score, "Regulatory_Safety_Risk": regulatory, "Valuation_Macro": valuation_macro}
    weights = rules["DRIVER_WEIGHTS"]; total_w = sum(weights.values())
    total_score = float(sum(scores[k] * weights.get(k, 0.0) for k in scores) / total_w) if total_w else 0.0
    if total_score >= 0.45: state, scale = "STRONG", rules["DRIVER_SCALE_STRONG"]
    elif total_score >= -0.15: state, scale = "STABLE", rules["DRIVER_SCALE_STABLE"]
    elif total_score >= -0.45: state, scale = "WEAK", rules["DRIVER_SCALE_WEAK"]
    else: state, scale = "BAD", rules["DRIVER_SCALE_BAD"]
    score_df = pd.DataFrame([{"driver": k, "score": v, "weight": weights.get(k, 0.0), "weighted": v * weights.get(k, 0.0)} for k, v in scores.items()])
    notes = {"ads_note": ads_note, "capex_note": capex_signal.get("note", ""), "margin_note": margin_note, "ai_ad_note": "Manual score: AI improves ad targeting, recommendation, conversion, and advertiser tooling.", "engagement_note": "Manual score: Reels, Feed, Threads, WhatsApp engagement and monetization.", "llama_note": "Manual score: Llama / Meta AI / AI agents adoption.", "capex_burden_note": "Manual score: +1 means AI CapEx burden is justified/efficient; -1 means spend pressure is rising."}
    return {"total_score": total_score, "driver_state": state, "driver_scale": float(scale), "score_df": score_df, "scores": scores, "notes": notes}


def compute_holdings(price: float, shares: float = META_SHARES, avg_cost: float = META_AVG_COST, equity_usd: float = EQUITY_USD, free_cash_usd: float = FREE_CASH_USD) -> pd.DataFrame:
    market_value = shares * price
    cost_value = shares * avg_cost
    unreal_pnl = market_value - cost_value
    return pd.DataFrame([{"ticker": CORE_TICKER, "shares": shares, "price": price, "market_value": market_value, "avg_cost": avg_cost, "cost_value": cost_value, "unreal_pnl": unreal_pnl, "unreal_pnl_pct": unreal_pnl / cost_value if cost_value > 0 else np.nan, "stock_ratio": market_value / equity_usd if equity_usd > 0 else np.nan, "cash_ratio": free_cash_usd / equity_usd if equity_usd > 0 else np.nan}]).set_index("ticker")


def build_buy_plan(stock_risk: Dict[str, Any], holdings: pd.DataFrame, res_macro: Dict[str, Any], manual: Dict[str, Any], rules: Dict[str, Any], equity_usd: float, free_cash_usd: float, haircut: float = 1.0, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    px = stock_risk["last_price"]
    pe_pack = compute_pe_pack(CORE_TICKER, px, rules, overrides=overrides)
    capex_series, capex_source = extract_capex_from_cashflow(CORE_TICKER)
    capex_signal = compute_capex_signal(capex_series, manual, rules); capex_signal["capex_source"] = capex_source
    peg_pack = compute_peg_pack(CORE_TICKER, pe_pack, capex_signal, manual, rules, overrides=overrides)
    fundamentals = fetch_fundamentals(CORE_TICKER, overrides=overrides)
    driver_pack = compute_driver_score(capex_signal, pe_pack, peg_pack, res_macro, fundamentals, manual, rules)
    valuation_scale = combine_valuation_scale(pe_pack["pe_scale"], peg_pack["peg_scale"], rules)
    trend_scale, driver_scale = float(stock_risk["trend_scale"]), float(driver_pack["driver_scale"])
    max_cash_buy_usd = max(0.0, free_cash_usd * haircut) * MAX_DAILY_CASH_USE_FRAC
    cash_usage_scale = 1.0
    reasons = []
    if stock_risk["atr_pct"] > rules["NO_BUY_IF_ATR_ABOVE"]:
        cash_usage_scale = 0.0; reasons.append(f"ATR too high: {pct_fmt(stock_risk['atr_pct'])}")
    if stock_risk["dd_120"] < rules["NO_BUY_IF_DD_BELOW"]:
        cash_usage_scale = 0.0; reasons.append(f"Drawdown too deep: {pct_fmt(stock_risk['dd_120'])}")
    if pe_pack.get("pe_block", False) or peg_pack.get("peg_block", False):
        cash_usage_scale = 0.0; reasons.append("PE/PEG hard block")
    regime, crisis_on = res_macro.get("regime", "UNKNOWN"), bool(res_macro.get("crisis_on", False))
    if rules.get("MACRO_HARD_BLOCK_ENABLE", True) and (crisis_on or regime == "CRISIS"):
        cash_usage_scale = 0.0; reasons.append(f"Macro hard block: {regime}")
    raw_budget = max_cash_buy_usd * trend_scale * valuation_scale * driver_scale * cash_usage_scale
    if raw_budget < MIN_TRADE_USD:
        raw_budget = 0.0
    shares = shares_from_usd(raw_budget, px)
    est_buy_usd = 0.0 if pd.isna(shares) else float(shares * px)
    action = "BUY" if est_buy_usd >= MIN_TRADE_USD and not pd.isna(shares) else "HOLD"
    if action == "HOLD" and not reasons:
        if trend_scale <= 0: reasons.append("Trend scale = 0")
        if max_cash_buy_usd < px and not ALLOW_FRACTIONAL: reasons.append("Cash not enough for 1 whole share")
        if raw_budget <= 0: reasons.append("Budget scale resulted in 0")
    return {"action": action, "ticker": CORE_TICKER, "price": px, "shares_to_buy": shares, "est_buy_usd": est_buy_usd, "free_cash_after": free_cash_usd - est_buy_usd, "trend_state": stock_risk["trend_state"], "trend_scale": trend_scale, "pe_pack": pe_pack, "peg_pack": peg_pack, "capex_signal": capex_signal, "driver_pack": driver_pack, "fundamentals": fundamentals, "valuation_scale": valuation_scale, "driver_scale": driver_scale, "cash_usage_scale": cash_usage_scale, "buy_scale_components": pd.DataFrame([{"component": "Trend", "scale": trend_scale}, {"component": "PE", "scale": pe_pack["pe_scale"]}, {"component": "PEG", "scale": peg_pack["peg_scale"]}, {"component": "Valuation", "scale": valuation_scale}, {"component": "Driver", "scale": driver_scale}, {"component": "Cash Usage", "scale": cash_usage_scale}]), "reasons": reasons, "macro": {"regime": regime, "crisis_on": crisis_on, "latest": res_macro.get("latest", {})}}


def run_system(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = config or {}
    equity_usd = float(cfg.get("equity_usd", EQUITY_USD))
    free_cash_usd = float(cfg.get("free_cash_usd", FREE_CASH_USD))
    shares = float(cfg.get("shares", META_SHARES))
    avg_cost = float(cfg.get("avg_cost", META_AVG_COST))
    haircut = float(cfg.get("haircut", HAIRCUT))
    end = cfg.get("end", DEFAULT_END)
    start = cfg.get("start", DEFAULT_START)
    manual = dict(META_MANUAL); manual.update(cfg.get("manual", {}) or {})
    rules = dict(RISK_RULES)
    if cfg.get("rules"):
        rules.update(cfg["rules"])
    overrides = cfg.get("overrides", {}) or {}
    stock_risk = compute_stock_risk(CORE_TICKER, end=end, rules=rules, avg_cost=avg_cost)
    holdings = compute_holdings(stock_risk["last_price"], shares=shares, avg_cost=avg_cost, equity_usd=equity_usd, free_cash_usd=free_cash_usd)
    macro = build_macro_dashboard(start, end, DEFAULT_LOOKBACK, DEFAULT_MACRO_WEIGHTS, DEFAULT_MACRO_THRESHOLDS, DEFAULT_DISLOC_THR, DEFAULT_FFILL_LIMIT)
    if macro is None:
        macro = {"regime": "DATA-UNSTABLE", "crisis_on": False, "latest": {"TotalScore": np.nan, "Coverage": 0.0}, "factors": pd.DataFrame(), "raw": pd.DataFrame(), "limits": decision_limits("DATA-UNSTABLE", False)}
    plan = build_buy_plan(stock_risk, holdings, macro, manual, rules, equity_usd, free_cash_usd, haircut, overrides=overrides)
    return {"config": cfg, "manual": manual, "rules": rules, "stock_risk": stock_risk, "holdings": holdings, "macro": macro, "plan": plan, "timestamp": datetime.now().isoformat(timespec="seconds")}
