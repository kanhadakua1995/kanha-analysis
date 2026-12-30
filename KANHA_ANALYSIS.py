"""
KANHA ANALYSIS — Read-only NIFTY 50 + SENSEX options strategy dashboard.
Data: Sahi market-data API only. No order placement functions are used.
Install: pip install -r requirements.txt
Run: streamlit run dashboard.py
"""
import os
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sahiapi import SahiAPI

load_dotenv()
IST = ZoneInfo("Asia/Kolkata")

st.set_page_config(page_title="KANHA ANALYSIS", page_icon="📈", layout="wide")
st.title("📈 KANHA ANALYSIS")
st.caption("Zing-style structured options signals | NIFTY 50 + SENSEX | Read-only")
st.info("Market-data analysis only. No orders are placed. Liquidity/stop clusters are estimates, not visible private orders.")


# Resolve index instruments from SAHI scrip master using company_name.
INDEX_COMPANY_NAMES = {
    "NIFTY 50": ["nifty 50"],
    "SENSEX": ["sensex", "bse sensex", "s&p bse sensex"],
}


@st.cache_data(ttl=3600, show_spinner=False)
def get_scrip_master(_api):
    return _api.get_instruments()


def resolve_index(_api, index_name):
    if index_name not in INDEX_COMPANY_NAMES:
        raise ValueError(f"Unsupported index: {index_name}")

    rows = get_scrip_master(_api)
    candidates = INDEX_COMPANY_NAMES[index_name]

    matches = [
        row for row in rows
        if str(row.get("company_name", "")).strip().lower()
        in candidates
        and row.get("id") is not None
    ]

    if not matches and index_name == "SENSEX":
        matches = [
            row for row in rows
            if "sensex" in str(
                row.get("company_name", "")
            ).strip().lower()
            and row.get("id") is not None
        ]

    if not matches:
        raise RuntimeError(
            f"{index_name} not found in SAHI scrip master."
        )

    return int(matches[0]["id"]), matches[0]["company_name"]


@st.cache_data(ttl=15, show_spinner=False)
def get_candles(_api, instrument_id, size, start_ms, end_ms):
    return _api.get_candles(instrument_id, size, start_ms, end_ms, include_partial=True)

@st.cache_data(ttl=3, show_spinner=False)
def get_quote(_api, instrument_id):
    return (_api.get_quotes(instrument_id).get("data") or {}).get(str(instrument_id))

@st.cache_data(ttl=45, show_spinner=False)
def get_expiries(_api, underlying_id):
    return _api.get_option_expiries(underlying_id).get("expiries", [])

@st.cache_data(ttl=15, show_spinner=False)
def get_chain(_api, underlying_id, expiry):
    return _api.get_option_chain(underlying_id, expiry)

def candles_frame(rows):
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
    df = df.dropna(subset=["open", "high", "low", "close"])
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert(IST)
    return df.reset_index(drop=True)

def add_features(df):
    if df.empty:
        return df
    x = df.copy()
    x["ema9"] = x.close.ewm(span=9, adjust=False).mean()
    x["ema21"] = x.close.ewm(span=21, adjust=False).mean()
    x["atr"] = (x.high - x.low).rolling(14).mean()
    x["body"] = (x.close - x.open).abs()
    x["range"] = (x.high - x.low).clip(lower=0.0001)
    x["vol_avg"] = x.volume.rolling(20).mean()
    return x

def resample(df, rule):
    if df.empty:
        return df.copy()
    indexed = df.set_index("time")
    out = indexed.resample(rule, origin="start_day", offset="9h15min", label="left", closed="left").agg(
        {"ts":"first","open":"first","high":"max","low":"min","close":"last","volume":"sum"}
    ).dropna(subset=["open","high","low","close"]).reset_index()
    return add_features(out)

def trend(df):
    if len(df) < 22:
        return "INSUFFICIENT"
    r = df.iloc[-1]
    if r.ema9 > r.ema21 and r.close > r.ema9:
        return "BULLISH"
    if r.ema9 < r.ema21 and r.close < r.ema9:
        return "BEARISH"
    return "SIDEWAYS"

def candle_signal(one, five, fifteen, index_quote):
    if min(len(one), len(five), len(fifteen)) < 22:
        return {"side":"WAIT", "why":["Need at least 22 candles on all timeframes."]}
    a = one.iloc[-1]
    recent = one.iloc[-21:-1]
    hi, lo = float(recent.high.max()), float(recent.low.min())
    t5, t15 = trend(five), trend(fifteen)
    body_ratio = float(a.body / a.range)
    volume_ok = pd.notna(a.vol_avg) and a.vol_avg > 0 and a.volume > 1.15 * a.vol_avg
    bull_sweep = a.low < lo and a.close > lo and a.close > a.open
    bear_sweep = a.high > hi and a.close < hi and a.close < a.open
    bull_break = a.close > hi and a.close > a.open
    bear_break = a.close < lo and a.close < a.open

    buy_qty = sell_qty = None
    if isinstance(index_quote, dict):
        buy_qty = index_quote.get("total_buy_qty")
        sell_qty = index_quote.get("total_sell_qty")
    depth_bias = None
    try:
        if buy_qty is not None and sell_qty is not None and (float(buy_qty)+float(sell_qty)) > 0:
            depth_bias = (float(buy_qty)-float(sell_qty))/(float(buy_qty)+float(sell_qty))
    except Exception:
        pass

    call = put = 0
    call_why, put_why = [], []
    if t5 == "BULLISH": call += 2; call_why.append("5m bullish structure")
    if t5 == "BEARISH": put += 2; put_why.append("5m bearish structure")
    if t15 == "BULLISH": call += 2; call_why.append("15m bullish bias")
    if t15 == "BEARISH": put += 2; put_why.append("15m bearish bias")
    if bull_sweep: call += 2; call_why.append("sell-side liquidity sweep and reclaim")
    if bear_sweep: put += 2; put_why.append("buy-side liquidity sweep and rejection")
    if bull_break: call += 2; call_why.append("1m swing-high breakout")
    if bear_break: put += 2; put_why.append("1m swing-low breakdown")
    if body_ratio >= .55 and a.close > a.open: call += 1; call_why.append("strong bullish candle")
    if body_ratio >= .55 and a.close < a.open: put += 1; put_why.append("strong bearish candle")
    if volume_ok and a.close > a.open: call += 1; call_why.append("above-average bullish volume")
    if volume_ok and a.close < a.open: put += 1; put_why.append("above-average bearish volume")
    if depth_bias is not None and depth_bias > .12: call += 1; call_why.append("visible order-book buy quantity advantage")
    if depth_bias is not None and depth_bias < -.12: put += 1; put_why.append("visible order-book sell quantity advantage")

    side, why = "WAIT", ["No confirmed setup; wait for next candle."]
    if call >= 5 and call >= put + 2 and t15 != "BEARISH":
        side, why = "CALL", call_why
    elif put >= 5 and put >= call + 2 and t15 != "BULLISH":
        side, why = "PUT", put_why
    return {"side":side, "why":why, "call_score":call, "put_score":put,
            "trend5":t5, "trend15":t15, "sweep_high":hi, "sweep_low":lo,
            "volume_ok":volume_ok, "depth_bias":depth_bias}

def option_legs(chain):
    rows = []
    for item in chain.get("strikes", []):
        strike = item.get("strike")
        for side, key in [("CE","ce"),("PE","pe")]:
            leg = item.get(key) or {}
            if not leg:
                continue
            rows.append({
                "side":side, "strike":float(strike)/100 if strike is not None else None,
                "instrument_id":leg.get("instrument_id"),
                "ltp":float(leg.get("last_trade_price",0))/100 if leg.get("last_trade_price") is not None else None,
                "oi":leg.get("open_interest"), "oi_change":leg.get("oi_change"),
                "volume":leg.get("volume"), "bid":leg.get("bid_price"),
                "ask":leg.get("ask_price"), "lot_size":leg.get("lot_size")
            })
    return pd.DataFrame(rows)

def make_option_plan(api, chain, signal):
    legs = option_legs(chain)
    if legs.empty or signal["side"] == "WAIT":
        return None, legs
    side = "CE" if signal["side"] == "CALL" else "PE"
    candidates = legs[(legs.side == side) & legs.ltp.notna() & (legs.ltp > 0)].copy()
    if candidates.empty:
        return None, legs
    spot = float(chain.get("last_price") or 0)/100
    if spot <= 0:
        return None, legs
    candidates["distance"] = (candidates.strike - spot).abs()
    candidates = candidates.sort_values("distance")
    # Choose closest strike with usable bid/ask, volume and OI. No guessed premium.
    for _, row in candidates.head(8).iterrows():
        try:
            iid = int(row.instrument_id)
            quote = get_quote(api, iid)
            if not quote:
                continue
            premium = float(quote.get("last_trade_price",0))/100
            bid = float(quote.get("best_bid_price",0) or 0)/100
            ask = float(quote.get("best_ask_price",0) or 0)/100
            if premium <= 0 or bid <= 0 or ask <= 0 or ask < bid:
                continue
            spread_pct = (ask-bid)/((ask+bid)/2)*100
            if spread_pct > 2.0:
                continue
            candles = get_candles(api, iid, "1m", int(time.time()*1000)-3*86400000, int(time.time()*1000))
            opt = candles_frame(candles.get("candles", []))
            if len(opt) < 15:
                continue
            opt = add_features(opt)
            atr = float(opt.atr.iloc[-1]) if pd.notna(opt.atr.iloc[-1]) else 0
            recent_low = float(opt.tail(5).low.min())
            recent_high = float(opt.tail(5).high.max())
            if signal["side"] == "CALL":
                entry = max(premium, ask)
                sl = min(recent_low, entry - max(atr, entry*0.08))
                risk = entry-sl
                t1, t2 = entry+1.5*risk, entry+2*risk
            else:
                entry = min(premium, bid) if bid > 0 else premium
                sl = max(recent_high, entry + max(atr, entry*0.08))
                risk = sl-entry
                t1, t2 = entry-1.5*risk, entry-2*risk
            if risk <= 0 or t2 <= 0:
                continue
            return {
                "contract":f"{row.strike:g} {side}",
                "premium":premium, "bid":bid, "ask":ask, "spread_pct":spread_pct,
                "entry":entry, "sl":sl, "t1":t1, "t2":t2,
                "oi":row.oi, "oi_change":row.oi_change, "volume":row.volume,
                "lot_size":row.lot_size, "instrument_id":iid
            }, legs
        except Exception:
            continue
    return None, legs

def show_chart(df, title):
    fig = go.Figure(go.Candlestick(x=df.time, open=df.open, high=df.high, low=df.low, close=df.close))
    fig.update_layout(title=title, height=300, xaxis_rangeslider_visible=False, margin=dict(l=5,r=5,t=35,b=5))
    return fig

key = os.getenv("SAHI_API_KEY","").strip()
secret = os.getenv("SAHI_API_SECRET","").strip()
if not key or not secret:
    st.error("SAHI_API_KEY / SAHI_API_SECRET .env file mein set karein. Credentials yahan chat mein share na karein.")
    st.stop()
try:
    api = connect_sahi(key, secret)
    st.success("SAHI market-data authentication successful.")
except Exception as exc:
    st.error(f"SAHI authentication failed: {type(exc).__name__}: {exc}")
    st.stop()

if st.button("🔄 MANUAL REFRESH", type="primary"):
    st.cache_data.clear()
    st.rerun()

start = int((datetime.now(IST)-timedelta(days=5)).timestamp()*1000)
end = int(datetime.now(IST).timestamp()*1000)

for name in ["NIFTY 50","SENSEX"]:
    st.divider()
    st.header(name)
    try:
        index_id, resolved_symbol = resolve_index(api, name)
        quote = get_quote(api, index_id)
        raw = get_candles(api, index_id, "1m", start, end).get("candles", [])
        one = add_features(candles_frame(raw))
        five = resample(one, "5min")
        fifteen = resample(one, "15min")
        if min(len(one),len(five),len(fifteen)) < 22:
            st.warning("Historical candles insufficient; signal paused.")
            continue
        signal = candle_signal(one,five,fifteen,quote)
        st.caption(f"Instrument: {resolved_symbol} | Last candle: {one.time.iloc[-1]}")
        if signal["side"] == "CALL":
            st.success("CALL — SETUP DETECTED")
        elif signal["side"] == "PUT":
            st.error("PUT — SETUP DETECTED")
        else:
            st.warning("WAIT — setup confirmation missing")
        c1,c2,c3 = st.columns(3)
        c1.metric("1m trend", trend(one))
        c2.metric("5m trend", signal["trend5"])
        c3.metric("15m trend", signal["trend15"])
        st.write("**Signal evidence**")
        for reason in signal["why"]:
            st.write("• "+reason)
        st.write(f"CALL score: {signal.get('call_score',0)} | PUT score: {signal.get('put_score',0)} | Volume confirmation: {'Yes' if signal.get('volume_ok') else 'No'}")
        if signal.get("depth_bias") is not None:
            st.write(f"Order-book imbalance estimate: {signal['depth_bias']:+.1%}")
        st.write(f"Liquidity reference (estimated): swing high {signal['sweep_high']:,.2f} | swing low {signal['sweep_low']:,.2f}")
        expiries = get_expiries(api,index_id)
        if not expiries:
            st.warning("SAHI option expiry list unavailable for this index.")
            continue
        expiry = st.selectbox(f"{name} option expiry", expiries, key=f"expiry_{name}")
        chain = get_chain(api,index_id,expiry)
        plan, legs = make_option_plan(api,chain,signal)
        if plan:
            st.subheader(f"Suggested contract: {plan['contract']}")
            a,b,c,d = st.columns(4)
            a.metric("Entry reference",f"₹{plan['entry']:.2f}")
            b.metric("Fixed SL",f"₹{plan['sl']:.2f}")
            c.metric("Target 1",f"₹{plan['t1']:.2f}")
            d.metric("Target 2",f"₹{plan['t2']:.2f}")
            st.caption(f"Premium LTP ₹{plan['premium']:.2f} | Bid ₹{plan['bid']:.2f} | Ask ₹{plan['ask']:.2f} | Spread {plan['spread_pct']:.2f}%")
            st.write(f"OI: {plan['oi']} | OI change: {plan['oi_change']} | Volume: {plan['volume']} | Lot size: {plan['lot_size']}")
            st.caption("Entry is a reference based on the option premium snapshot; verify it has not moved before any manual decision.")
        elif signal["side"] != "WAIT":
            st.warning("Underlying setup detected, but no liquid option contract with fresh candles and usable bid/ask was found. No premium levels shown.")
        if not legs.empty:
            st.write("**Nearby option-chain OI / volume snapshot**")
            st.dataframe(legs.head(20),use_container_width=True,hide_index=True)
        st.plotly_chart(show_chart(one.tail(100),f"{name} — 1 minute"),use_container_width=True)
        st.plotly_chart(show_chart(five.tail(80),f"{name} — 5 minute"),use_container_width=True)
        st.plotly_chart(show_chart(fifteen.tail(60),f"{name} — 15 minute"),use_container_width=True)
    except Exception as exc:
        st.error(f"{name} analysis error: {type(exc).__name__}: {exc}")

st.divider()
st.caption("Experimental decision support only. No orders are placed. Stop-loss clusters are inferred, not directly observable. Validate via historical backtest and paper trading before considering real trades.")
