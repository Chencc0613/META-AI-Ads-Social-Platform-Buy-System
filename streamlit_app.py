from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import meta_ai_ads_buy_system as core

APP_BUILD_VERSION = "META_AI_ADS_APP_V1_2026_06_15"

st.set_page_config(
    page_title="META AI Ads + Social Platform Buy System",
    page_icon="🔵",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1360px; }
[data-testid="stSidebar"] { background: #0B0F17; }
.card {
    background: #111827;
    border: 1px solid #263244;
    border-radius: 18px;
    padding: 18px 20px;
    min-height: 118px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.18);
}
.card .label { color:#F9FAFB; font-weight: 800; font-size: 0.95rem; }
.card .value { color:#FFFFFF; font-size: 1.75rem; font-weight: 900; margin-top: 6px; }
.badge-green, .badge-red, .badge-yellow, .badge-gray {
    display:inline-block; padding:5px 10px; border-radius:999px; font-weight:800; margin-top:8px;
}
.badge-green { background:#14532D; color:#4ADE80; }
.badge-red { background:#5B1A1A; color:#F87171; }
.badge-yellow { background:#713F12; color:#FBBF24; }
.badge-gray { background:#1F2937; color:#CBD5E1; }
.big-action-buy {
    background: linear-gradient(135deg, #14532D, #166534);
    border: 1px solid #22C55E;
    border-radius: 22px;
    padding: 24px;
}
.big-action-hold {
    background: linear-gradient(135deg, #422006, #713F12);
    border: 1px solid #F59E0B;
    border-radius: 22px;
    padding: 24px;
}
.big-action-title { font-size: 2.4rem; font-weight: 950; color:white; }
.big-action-sub { color:#F9FAFB; font-size:1.05rem; margin-top: 6px; }
hr { border-color:#263244; }
.stTabs [data-baseweb="tab-list"] { gap: 16px; }
.stTabs [data-baseweb="tab"] { font-weight: 850; }
@media (max-width: 760px) {
    .card { min-height: 96px; padding: 14px 15px; }
    .card .value { font-size: 1.45rem; }
    .big-action-title { font-size: 1.85rem; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def is_nan(x: Any) -> bool:
    try:
        return bool(pd.isna(x))
    except Exception:
        return False


def safe_json_obj(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, int, bool)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return safe_json_obj(obj.item())
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        df = obj.copy()
        df = df.reset_index()
        for c in df.columns:
            df[c] = df[c].map(safe_json_obj)
        return df.to_dict(orient="records")
    if isinstance(obj, pd.Series):
        s = obj.copy()
        s.index = s.index.map(lambda x: x.isoformat() if hasattr(x, "isoformat") else str(x))
        return {str(k): safe_json_obj(v) for k, v in s.to_dict().items()}
    if isinstance(obj, dict):
        return {str(k): safe_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [safe_json_obj(x) for x in obj]
    if hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except Exception:
            pass
    try:
        if is_nan(obj):
            return None
    except Exception:
        pass
    return str(obj)


def safe_json_dumps(obj: Any) -> str:
    try:
        return json.dumps(safe_json_obj(obj), ensure_ascii=False, indent=2)
    except Exception as e:
        fallback = {"json_export_error": str(e), "message": "Object could not be fully serialized; showing simplified string."}
        return json.dumps(fallback, ensure_ascii=False, indent=2)


def fmt_money(x: Any, digits: int = 2) -> str:
    x = core._safe_float(x)
    if pd.isna(x):
        return "NA"
    return f"${x:,.{digits}f}"


def fmt_num(x: Any, digits: int = 2) -> str:
    x = core._safe_float(x)
    if pd.isna(x):
        return "NA"
    return f"{x:,.{digits}f}"


def fmt_pct(x: Any, digits: int = 2) -> str:
    x = core._safe_float(x)
    if pd.isna(x):
        return "NA"
    return f"{x * 100:.{digits}f}%"


def badge_class(value: Any, good_positive: bool = True) -> str:
    v = core._safe_float(value)
    if pd.isna(v):
        return "badge-gray"
    if good_positive:
        if v > 0: return "badge-green"
        if v < 0: return "badge-red"
    else:
        if v < 0: return "badge-green"
        if v > 0: return "badge-red"
    return "badge-yellow"


def metric_card(label: str, value: str, sub: str = "", tone: str = "green") -> None:
    cls = {"green":"badge-green", "red":"badge-red", "yellow":"badge-yellow", "gray":"badge-gray"}.get(tone, "badge-gray")
    st.markdown(f"""
    <div class="card">
      <div class="label">{label}</div>
      <div class="value">{value}</div>
      <span class="{cls}">{sub}</span>
    </div>
    """, unsafe_allow_html=True)


st.sidebar.title("🔵 META AI Ads")
st.sidebar.caption(f"Build: {APP_BUILD_VERSION}")

with st.sidebar.expander("帳戶 / 持股", expanded=True):
    equity_usd = st.number_input("Equity USD", min_value=0.0, value=float(core.EQUITY_USD), step=100.0)
    free_cash_usd = st.number_input("Free Cash USD", min_value=0.0, value=float(core.FREE_CASH_USD), step=50.0)
    shares = st.number_input("META Shares", min_value=0.0, value=float(core.META_SHARES), step=1.0)
    avg_cost = st.number_input("META Avg Cost", min_value=0.0, value=float(core.META_AVG_COST), step=1.0)
    haircut = st.slider("Cash haircut", 0.0, 1.0, float(core.HAIRCUT), 0.05)

with st.sidebar.expander("Ads / Family Apps 財報輸入", expanded=True):
    ads_growth = st.number_input("Ads Revenue Growth YoY %", value=0.0, step=1.0) / 100.0
    family_apps_margin = st.number_input("Family Apps Operating Margin %", value=0.0, step=1.0) / 100.0
    guidance_surprise = st.number_input("Revenue guidance surprise %", value=0.0, step=1.0) / 100.0
    use_ads_inputs = st.checkbox("啟用 Ads / Family Apps 數字輸入", value=False)

with st.sidebar.expander("META Driver 分數", expanded=True):
    ai_ad_eff = st.slider("AI Ad Efficiency", -1.0, 1.0, 0.0, 0.05)
    llama_ai = st.slider("Llama / AI Agents", -1.0, 1.0, 0.0, 0.05)
    reels_threads = st.slider("Reels / Threads / AI Studio", -1.0, 1.0, 0.0, 0.05)
    family_apps_fcf = st.slider("Family Apps FCF", -1.0, 1.0, 0.0, 0.05)
    ads_monetization = st.slider("Ads Monetization", -1.0, 1.0, 0.0, 0.05)
    whatsapp_threads = st.slider("WhatsApp / Threads", -1.0, 1.0, 0.0, 0.05)
    ai_capex_burden = st.slider("AI CapEx Burden", -1.0, 1.0, 0.0, 0.05, help="+1 = 壓力下降；-1 = 壓力升高")
    regulatory = st.slider("Regulatory / Safety Risk", -1.0, 1.0, 0.0, 0.05, help="+1 = 風險緩解；-1 = 風險升高")

with st.sidebar.expander("估值 / 財務資料覆蓋", expanded=False):
    st.caption("yfinance 抓不到或你想用 Non-GAAP / TTM 數字時再填。留 0 代表不用覆蓋。")
    forward_pe_ov = st.number_input("Forward PE override", min_value=0.0, value=0.0, step=0.5)
    trailing_pe_ov = st.number_input("Trailing PE override", min_value=0.0, value=0.0, step=0.5)
    forward_eps_ov = st.number_input("Forward EPS override", min_value=0.0, value=0.0, step=0.1)
    trailing_eps_ov = st.number_input("Trailing EPS override", min_value=0.0, value=0.0, step=0.1)
    gross_margin_ov = st.number_input("Gross margin override %", min_value=0.0, value=0.0, step=1.0) / 100.0
    operating_margin_ov = st.number_input("Operating margin override %", min_value=0.0, value=0.0, step=1.0) / 100.0
    fcf_margin_ov = st.number_input("FCF margin override %", min_value=0.0, value=0.0, step=1.0) / 100.0

with st.sidebar.expander("系統規則", expanded=False):
    trend_mode = st.selectbox("Trend mode", ["BALANCED", "LOOSE", "STRICT"], index=0)
    allow_below_ma200 = st.checkbox("允許低於 MA200 仍小買", value=True)
    pe_source = st.selectbox("PE source", ["FORWARD", "BLENDED", "CONSERVATIVE", "TRAILING"], index=0)
    manual_growth = st.slider("Manual EPS growth fallback %", 5.0, 45.0, float(core.RISK_RULES["MANUAL_EPS_GROWTH"] * 100), 1.0) / 100.0

manual = dict(core.META_MANUAL)
manual.update({
    "AI_AD_EFFICIENCY_SCORE": ai_ad_eff,
    "LLAMA_AI_AGENT_SCORE": llama_ai,
    "REELS_THREADS_SCORE": reels_threads,
    "FAMILY_APPS_FCF_SCORE": family_apps_fcf,
    "ADS_MONETIZATION_SCORE": ads_monetization,
    "WHATSAPP_THREADS_PLATFORM_SCORE": whatsapp_threads,
    "AI_CAPEX_BURDEN_SCORE": ai_capex_burden,
    "REGULATORY_SAFETY_RISK_SCORE": regulatory,
})
if use_ads_inputs:
    manual.update({
        "ADS_REVENUE_GROWTH_YOY": ads_growth,
        "FAMILY_APPS_OPERATING_MARGIN": family_apps_margin,
        "REVENUE_GUIDANCE_SURPRISE": guidance_surprise,
    })

rules = {
    "BUY_TREND_MODE": trend_mode,
    "NO_BUY_BELOW_MA200": not allow_below_ma200,
    "PE_SOURCE": pe_source,
    "MANUAL_EPS_GROWTH": manual_growth,
}

overrides = {}
for k, v in {
    "forward_pe": forward_pe_ov,
    "trailing_pe": trailing_pe_ov,
    "forward_eps": forward_eps_ov,
    "trailing_eps": trailing_eps_ov,
    "gross_margin": gross_margin_ov,
    "operating_margin": operating_margin_ov,
    "fcf_margin": fcf_margin_ov,
}.items():
    if v and v > 0:
        overrides[k] = v

config = {
    "equity_usd": equity_usd,
    "free_cash_usd": free_cash_usd,
    "shares": shares,
    "avg_cost": avg_cost,
    "haircut": haircut,
    "manual": manual,
    "rules": rules,
    "overrides": overrides,
}

st.title("🔵 META AI Ads CapEx Buy System")
st.caption("AI ad efficiency + Reels/Threads engagement + Llama/Meta AI + Family Apps cash-flow dashboard. Manual execution only, no auto order.")

try:
    with st.spinner("抓取 META / market data..."):
        result = core.run_system(config)
except Exception as e:
    st.error("系統執行失敗。通常是 yfinance 暫時抓不到資料，或部署環境網路不穩。")
    st.exception(e)
    st.stop()

plan = result["plan"]
risk = result["stock_risk"]
macro = result["macro"]
pe = plan["pe_pack"]
peg = plan["peg_pack"]
driver = plan["driver_pack"]
fund = plan["fundamentals"]
capex = plan["capex_signal"]
holdings = result["holdings"]

if plan["action"] == "BUY":
    st.markdown(f"""
    <div class="big-action-buy">
      <div class="big-action-title">BUY {fmt_num(plan['shares_to_buy'], 0)} share(s)</div>
      <div class="big-action-sub">Estimated buy {fmt_money(plan['est_buy_usd'], 0)} ｜ Price {fmt_money(plan['price'])} ｜ Driver {driver['driver_state']}</div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div class="big-action-hold">
      <div class="big-action-title">HOLD</div>
      <div class="big-action-sub">No buy signal ｜ Price {fmt_money(plan['price'])} ｜ Trend {plan['trend_state']} ｜ Driver {driver['driver_state']}</div>
    </div>
    """, unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("META Price", fmt_money(plan["price"]), f"DD120 {fmt_pct(risk['dd_120'])}", "green" if risk["dd_120"] > -0.1 else "yellow")
with c2:
    metric_card("Est Buy", fmt_money(plan["est_buy_usd"], 0), f"Cash left {fmt_money(plan['free_cash_after'], 0)}", "green" if plan["action"] == "BUY" else "gray")
with c3:
    metric_card("Driver Score", fmt_num(driver["total_score"], 2), driver["driver_state"], "green" if driver["total_score"] > 0 else "yellow")
with c4:
    metric_card("Valuation Scale", fmt_num(plan["valuation_scale"], 2), f"PE {pe.get('pe_state')} / PEG {peg.get('peg_state')}", "green" if plan["valuation_scale"] >= 1 else "yellow")

c5, c6, c7, c8 = st.columns(4)
with c5:
    metric_card("Forward PE", fmt_num(pe.get("forward_pe")), f"Selected {fmt_num(pe.get('selected_pe'))}", "green" if pe.get("pe_scale", 1) >= 1 else "yellow")
with c6:
    metric_card("AI PEG", fmt_num(peg.get("peg")), f"Growth {fmt_num(peg.get('used_growth_pct'))}%", "green" if peg.get("peg_scale", 1) >= 1 else "yellow")
with c7:
    metric_card("Margin / FCF", fmt_pct(fund.get("operating_margin")), f"FCF {fmt_pct(fund.get('fcf_margin'))}", "green")
with c8:
    metric_card("Macro", macro.get("regime", "NA"), f"Risk {core.pretty(macro.get('latest', {}).get('TotalScore', np.nan))}", "green" if macro.get("regime") in ["RISK-ON", "NEUTRAL"] else "yellow")

tab_decision, tab_drivers, tab_valuation, tab_risk, tab_capex, tab_data = st.tabs(["決策", "驅動因子", "估值", "風險 / 宏觀", "META CapEx", "資料"])

with tab_decision:
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Price / Trend")
        close = risk["close"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=close.index, y=close.values, name="META", line=dict(width=2)))
        fig.add_trace(go.Scatter(x=close.index, y=close.rolling(50).mean(), name="MA50", line=dict(width=2)))
        fig.add_trace(go.Scatter(x=close.index, y=close.rolling(200).mean(), name="MA200", line=dict(width=2)))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), template="plotly_dark", legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Buy Scale Components")
        comp = plan["buy_scale_components"]
        fig2 = px.bar(comp, x="component", y="scale", text="scale", template="plotly_dark")
        fig2.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig2.update_layout(height=360, yaxis_range=[0, max(1.25, float(comp["scale"].max()) + 0.2)], margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig2, use_container_width=True)
        st.subheader("決策原因")
        st.json(plan.get("reasons", []))

with tab_drivers:
    st.subheader("META Driver Score")
    score_df = driver["score_df"].copy()
    fig = px.bar(score_df, x="driver", y="score", text="score", template="plotly_dark", hover_data=["weight", "weighted"])
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(height=430, yaxis_range=[-1.1, 1.1], margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(score_df, use_container_width=True)
    st.subheader("Driver Notes")
    st.json(driver.get("notes", {}))

with tab_valuation:
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Selected PE", fmt_num(pe.get("selected_pe")), pe.get("pe_state", ""), "green" if pe.get("pe_scale", 1) >= 1 else "yellow")
    with c2:
        metric_card("PEG", fmt_num(peg.get("peg")), peg.get("peg_state", ""), "green" if peg.get("peg_scale", 1) >= 1 else "yellow")
    with c3:
        metric_card("Used Growth", f"{fmt_num(peg.get('used_growth_pct'))}%", peg.get("growth_quality", ""), "green")
    st.subheader("PE Pack")
    st.json(safe_json_obj(pe))
    st.subheader("PEG Pack")
    st.json(safe_json_obj(peg))

with tab_risk:
    st.subheader("Risk Summary")
    risk_cols = st.columns(4)
    risk_cols[0].metric("ATR %", fmt_pct(risk["atr_pct"]))
    risk_cols[1].metric("Sigma 60", fmt_pct(risk["sigma_60"]))
    risk_cols[2].metric("DD 120", fmt_pct(risk["dd_120"]))
    risk_cols[3].metric("Trend", plan["trend_state"])
    st.subheader("Macro Factors")
    factors = macro.get("factors", pd.DataFrame())
    if isinstance(factors, pd.DataFrame) and not factors.empty:
        latest_factors = factors.tail(180)
        fig = go.Figure()
        for col in ["Liquidity", "Credit", "Volatility", "Growth", "Rate", "Geo", "TotalScore"]:
            if col in latest_factors.columns:
                fig.add_trace(go.Scatter(x=latest_factors.index, y=latest_factors[col], name=col))
        fig.update_layout(height=420, template="plotly_dark", margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
    st.json(safe_json_obj({"regime": macro.get("regime"), "crisis_on": macro.get("crisis_on"), "latest": macro.get("latest"), "flags": macro.get("crisis_flags", {})}))

with tab_capex:
    st.subheader("META CapEx Signal")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Quality", capex.get("quality", "NA"))
    c2.metric("Score", fmt_num(capex.get("score")))
    c3.metric("QoQ", fmt_pct(capex.get("qoq")))
    c4.metric("YoY", fmt_pct(capex.get("yoy")))
    st.caption(capex.get("note", ""))
    tbl = capex.get("table", pd.DataFrame())
    if isinstance(tbl, pd.DataFrame) and not tbl.empty:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=tbl.index, y=tbl["capex"], name="CapEx"))
        if "capex_ttm" in tbl.columns:
            fig.add_trace(go.Scatter(x=tbl.index, y=tbl["capex_ttm"], name="CapEx TTM", yaxis="y2"))
            fig.update_layout(yaxis2=dict(overlaying="y", side="right"))
        fig.update_layout(height=420, template="plotly_dark", margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(tbl, use_container_width=True)
    else:
        st.info("yfinance 沒抓到 META CapEx 表，仍可用手動 AI Ad Efficiency 分數運作。")

with tab_data:
    st.subheader("Holdings")
    st.dataframe(holdings, use_container_width=True)
    st.subheader("Fundamentals")
    st.json(safe_json_obj(fund))
    st.subheader("Raw Result Export")
    clean_result = safe_json_obj(result)
    json_payload = safe_json_dumps(result)
    st.download_button("下載 JSON", data=json_payload, file_name="meta_buy_system_result.json", mime="application/json")
    try:
        csv = driver["score_df"].to_csv(index=False).encode("utf-8-sig")
        st.download_button("下載 Driver CSV", data=csv, file_name="meta_driver_score.csv", mime="text/csv")
    except Exception as e:
        st.warning(f"CSV export skipped: {e}")
    with st.expander("完整 clean result"):
        st.json(clean_result)
