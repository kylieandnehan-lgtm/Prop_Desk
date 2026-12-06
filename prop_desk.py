import glob
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="MASTER_10 — Institutional Quant Portfolio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= CUSTOM INSTITUTIONAL CSS =================
st.markdown("""
<style>
    .stApp { background: #070a12; color: #f1f5f9; }
    section[data-testid="stSidebar"] { background: #0d121f; border-right: 1px solid #1e293b; }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #111827, #0c1220);
        border: 1px solid #1e293b; padding: 16px 18px; border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.25);
    }
    div[data-testid="stMetricLabel"] { color: #94a3b8; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.04em; }
    div[data-testid="stMetricValue"] { font-size: 1.65rem; font-weight: 700; color: #f8fafc; }
    .hero-banner {
        background: linear-gradient(135deg, #111827 0%, #172033 50%, #0f172a 100%);
        border: 1px solid #1e293b; border-left: 4px solid #f97316;
        border-radius: 12px; padding: 20px 24px; margin-bottom: 20px;
    }
    .hero-title { font-size: 1.9rem; font-weight: 800; color: #f8fafc; margin: 0; }
    .hero-sub { color: #94a3b8; font-size: 0.95rem; margin-top: 6px; }
    .stButton > button {
        border-radius: 8px; border: 1px solid #334155; background: #172033; color: #e2e8f0;
        padding: 0.25rem 0.65rem; font-size: 0.8rem; font-weight: 600;
    }
    .stButton > button:hover { border-color: #f97316; color: #f97316; background: #1e293b; }
    div[data-testid="stTabs"] button { font-weight: 600; font-size: 0.95rem; }
</style>
""", unsafe_allow_html=True)

PROP_PRESETS = {
    "Topstep $50k Combine (EOD)": {"target": 3000, "max_dd": 2000, "daily_loss": 1000},
    "Topstep $100k Combine (EOD)": {"target": 6000, "max_dd": 3000, "daily_loss": 2000},
    "Topstep $150k Combine (EOD)": {"target": 9000, "max_dd": 4500, "daily_loss": 3000},
    "Apex $50k Eval (Trailing)": {"target": 3000, "max_dd": 2500, "daily_loss": 2500},
    "FTMO $100k Phase 1 (Static)": {"target": 10000, "max_dd": 10000, "daily_loss": 5000},
    "Custom Ruleset": {"target": 3000, "max_dd": 2000, "daily_loss": 1000},
}

if "removed_sleeves" not in st.session_state:
    st.session_state.removed_sleeves = set()


# ================= DATA & ANALYTICS ENGINE =================
@st.cache_data
def load_sleeves(folder: str):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    out = {}
    for fp in files:
        try:
            df = pd.read_csv(fp)
        except Exception:
            continue
        if df.empty or len(df) < 5:
            continue
        df.columns = [c.strip().lower() for c in df.columns]
        d_col = next((c for c in ["date", "timestamp", "exit_time", "exit_date", "entry_time", "datetime"] if c in df.columns), None)
        r_col = next((c for c in ["net_r", "r_mult", "r_multiple", "r", "pnl_r"] if c in df.columns), None)
        if not d_col or not r_col:
            continue
        df["dt"] = pd.to_datetime(df[d_col], errors="coerce")
        df["r_val"] = pd.to_numeric(df[r_col], errors="coerce")
        df = df.dropna(subset=["dt", "r_val"]).sort_values("dt")
        df["trade_date"] = df["dt"].dt.normalize()
        if len(df) >= 5:
            out[os.path.splitext(os.path.basename(fp))[0]] = df[["dt", "trade_date", "r_val"]].reset_index(drop=True)
    return out


@st.cache_data
def eval_health(r_series: np.ndarray, lookback: int, n_sims: int = 2000):
    n = len(r_series)
    eq = np.cumsum(r_series)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    curr_dd = abs((eq - peak)[-1])
    max_dd = abs((eq - peak).min())

    lb = min(lookback, n)
    rec = r_series[-lb:]
    rec_eq = np.cumsum(rec)
    rec_dd = abs((rec_eq - np.maximum.accumulate(np.insert(rec_eq, 0, 0.0))[1:]).min())
    rec_r = float(rec.sum())

    rng = np.random.default_rng(42)
    sim_paths = np.empty((n_sims, lb))
    sim_dds = np.empty(n_sims)
    for i in range(n_sims):
        s = rng.choice(r_series, size=lb, replace=True)
        se = np.cumsum(s)
        sim_paths[i] = se
        sim_dds[i] = abs((se - np.maximum.accumulate(np.insert(se, 0, 0.0))[1:]).min())

    dd_pct = float((sim_dds <= curr_dd).mean() * 100.0)
    ret_pct = float((sim_paths[:, -1] <= rec_r).mean() * 100.0)

    if curr_dd >= max_dd * 1.25 or dd_pct >= 98.0 or ret_pct <= 2.0:
        status = "CRITICAL"
    elif dd_pct >= 90.0 or ret_pct <= 10.0:
        status = "WARNING"
    else:
        status = "GOOD"

    std = float(r_series.std(ddof=1)) if n > 1 else 1.0
    t_stat = float(r_series.mean()) / (std / np.sqrt(n)) if std > 0 else 0.0
    gp = r_series[r_series > 0].sum()
    gl = abs(r_series[r_series < 0].sum())
    pf = gp / gl if gl > 0 else np.inf

    return {
        "status": status, "trades": n, "wr": float((r_series > 0).mean() * 100),
        "avg_r": float(r_series.mean()), "total_r": float(eq[-1]), "curr_dd": curr_dd,
        "max_dd": max_dd, "t_stat": t_stat, "pf": pf, "lb_n": lb, "lb_r": rec_r,
        "lb_wr": float((rec > 0).mean() * 100), "lb_avg_r": float(rec.mean()),
        "lb_dd": rec_dd, "ret_pct": ret_pct, "dd_pct": dd_pct,
        "p05": np.percentile(sim_paths, 5, axis=0),
        "p50": np.percentile(sim_paths, 50, axis=0),
        "p95": np.percentile(sim_paths, 95, axis=0),
    }


def eval_daily_r_metrics(daily_r: pd.Series, label: str, risk_pct: float = 0.005):
    if daily_r.empty or len(daily_r) < 5:
        return None
    ret = daily_r * risk_pct
    eq = 100_000.0 * (1.0 + ret).cumprod()
    yrs = max((daily_r.index[-1] - daily_r.index[0]).days / 365.25, 0.5)
    cagr = ((eq.iloc[-1] / 100_000.0) ** (1.0 / yrs) - 1.0) * 100.0
    dd = ((eq / eq.cummax()) - 1.0).min() * 100.0
    sd = ret.std(ddof=1)
    sh = (ret.mean() / sd) * np.sqrt(252) if sd > 0 else 0.0
    gp, gl = daily_r[daily_r > 0].sum(), abs(daily_r[daily_r < 0].sum())
    pf = gp / gl if gl > 0 else np.inf
    return {
        "Stress Test": label,
        "Net R": round(daily_r.sum(), 1),
        "Profit Factor": round(pf, 2),
        "Sharpe": round(sh, 2),
        "CAGR %": round(cagr, 1),
        "MaxDD %": round(dd, 1),
        "Worst Day (R)": round(daily_r.min(), 2),
        "Verdict": "PASS" if (sh >= 0.8 and daily_r.sum() > 0) else ("WATCH" if daily_r.sum() > 0 else "FAIL"),
    }


def run_prop_sim(daily_r, risk_usd, target, max_dd, daily_loss, n_sims=2000):
    rng = np.random.default_rng(123)
    passed, failed, days = 0, 0, []
    for _ in range(n_sims):
        eq, pk = 0.0, 0.0
        for d in range(1, 505):
            pnl = rng.choice(daily_r) * risk_usd
            if pnl <= -daily_loss:
                failed += 1; break
            eq += pnl
            if eq > pk: pk = eq
            if eq >= target:
                passed += 1; days.append(d); break
            if (pk - eq) >= max_dd or eq <= -max_dd:
                failed += 1; break
    return passed / n_sims * 100, failed / n_sims * 100, (float(np.median(days)) if days else np.nan)


# ================= SIDEBAR NAVIGATION =================
st.sidebar.title("⚡ MASTER_10")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Executive Overview", "🔬 Strategy Deep-Dive", "🛡️ Torture & Kill Tests", "🏦 Prop Firm Simulator"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
folder = st.sidebar.text_input("Sleeves Folder", value="sleeves")
lookback = st.sidebar.slider("Trailing Lookback (Trades)", 10, 300, 50, 10)
risk_usd = st.sidebar.slider("Base Risk / Trade ($)", 50, 1000, 200, 25)

all_sleeves = load_sleeves(folder)
if not all_sleeves:
    st.error(f"No valid sleeve CSVs found in `{folder}/`. Run `python export_master10_sleeves.py` first.")
    st.stop()

active_names = [s for s in all_sleeves if s not in st.session_state.removed_sleeves]

if st.session_state.removed_sleeves:
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Removed Sleeves ({len(st.session_state.removed_sleeves)})")
    for rem in sorted(st.session_state.removed_sleeves):
        if st.sidebar.button(f"+ Restore {rem}", key=f"res_{rem}", width="stretch"):
            st.session_state.removed_sleeves.discard(rem)
            st.rerun()
    if st.sidebar.button("↺ Restore All", width="stretch"):
        st.session_state.removed_sleeves = set()
        st.rerun()

if not active_names:
    st.warning("All strategies are currently hidden. Restore at least one in the sidebar.")
    st.stop()

# Precompute active portfolio daily R matrix
health_map = {name: eval_health(all_sleeves[name]["r_val"].values, lookback) for name in active_names}
daily_frames = [all_sleeves[s].groupby("trade_date")["r_val"].sum().rename(s) for s in active_names]
port = pd.concat(daily_frames, axis=1).fillna(0.0).sort_index()
port["Portfolio_R"] = port.sum(axis=1)
eq_r = port["Portfolio_R"].cumsum()
dd_r = eq_r - eq_r.cummax()
port_sharpe = (port["Portfolio_R"].mean() / port["Portfolio_R"].std(ddof=1)) * np.sqrt(252) if port["Portfolio_R"].std() > 0 else 0.0
total_trades = sum(health_map[s]["trades"] for s in active_names)


# ==============================================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ==============================================================================
if page == "🏠 Executive Overview":
    st.markdown(f"""
    <div class="hero-banner">
        <div class="hero-title">⚡ MASTER_10 Quantitative Portfolio</div>
        <div class="hero-sub">Multi-Asset Systematic Futures & FX Architecture • 10-Year Verified Out-of-Sample History • {len(active_names)} Active Sleeves</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Sleeves", f"{len(active_names)} / {len(all_sleeves)}")
    c2.metric("Portfolio Sharpe", f"{port_sharpe:.2f}")
    c3.metric("Total Net R", f"{eq_r.iloc[-1]:+,.1f}R")
    c4.metric("Max Drawdown (R)", f"{dd_r.min():.1f}R")
    c5.metric("Total Trades", f"{total_trades:,}")

    st.markdown("### Active Sleeve Board")
    hdr = st.columns([2.5, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.7])
    for col, lbl in zip(hdr, ["Strategy", "Health", f"Last {lookback} R", f"Last {lookback} WR", f"Last {lookback} DD", "Ret %ile", "All Total R", "t-Stat", "Drop"]):
        col.markdown(f"**{lbl}**")

    for name in active_names:
        h = health_map[name]
        badge = "🟢 GOOD" if h["status"] == "GOOD" else ("🟡 WARN" if h["status"] == "WARNING" else "🔴 CRIT")
        c = st.columns([2.5, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.7])
        c[0].markdown(f"`{name}`")
        c[1].markdown(badge)
        c[2].markdown(f"**{h['lb_r']:+.1f}R**")
        c[3].markdown(f"{h['lb_wr']:.1f}%")
        c[4].markdown(f"-{h['lb_dd']:.1f}R")
        c[5].markdown(f"{h['ret_pct']:.0f}%")
        c[6].markdown(f"{h['total_r']:+.1f}R")
        c[7].markdown(f"{h['t_stat']:+.2f}")
        if c[8].button("✕", key=f"rm_{name}", help=f"Remove {name}"):
            st.session_state.removed_sleeves.add(name)
            st.rerun()

    st.markdown("---")
    t1, t2, t3 = st.tabs(["📈 Combined Equity & Drawdown", "📅 Monthly Returns Heatmap (R)", "🔗 Sleeve Correlation Matrix"])
    with t1:
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=eq_r.index, y=eq_r * risk_usd, name="Equity ($)", line=dict(color="#f97316", width=2.5)))
        fig_eq.add_trace(go.Scatter(x=dd_r.index, y=dd_r * risk_usd, name="Drawdown ($)", fill="tozeroy", line=dict(color="#ef4444", width=1)))
        fig_eq.update_layout(template="plotly_dark", height=400, yaxis_title="Cumulative PnL ($)", hovermode="x unified", margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_eq, width="stretch")

    with t2:
        m_df = port["Portfolio_R"].resample("ME").sum().to_frame("R")
        m_df["Year"] = m_df.index.year
        m_df["Month"] = m_df.index.strftime("%b")
        months_ord = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        piv_m = m_df.pivot(index="Year", columns="Month", values="R").reindex(columns=months_ord)
        fig_hm = px.imshow(piv_m, text_auto=".1f", color_continuous_scale="RdYlGn", color_continuous_midpoint=0, aspect="auto")
        fig_hm.update_layout(template="plotly_dark", height=400, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_hm, width="stretch")

    with t3:
        if len(active_names) > 1:
            fig_corr = px.imshow(port[active_names].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
            fig_corr.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig_corr, width="stretch")
        else:
            st.info("Keep at least 2 active sleeves to view correlations.")


# ==============================================================================
# PAGE 2: STRATEGY DEEP-DIVE
# ==============================================================================
elif page == "🔬 Strategy Deep-Dive":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">🔬 Strategy Deep-Dive & Trade Anatomy</div>
        <div class="hero-sub">Inspect trailing Monte Carlo health cones, yearly consistency, return distributions, and full trade logs.</div>
    </div>
    """, unsafe_allow_html=True)

    inspect = st.selectbox("Select Strategy", active_names)
    df_i = all_sleeves[inspect].copy()
    hi = health_map[inspect]
    lb_n = hi["lb_n"]
    rec_df = df_i.tail(lb_n).copy().reset_index(drop=True)
    rec_df["#"] = np.arange(1, lb_n + 1)
    rec_df["cum_r"] = rec_df["r_val"].cumsum()

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Health Status", hi["status"])
    m2.metric(f"Last {lb_n} Net R", f"{hi['lb_r']:+.1f}R", delta=f"{hi['ret_pct']:.0f}th %ile")
    m3.metric(f"Last {lb_n} Win %", f"{hi['lb_wr']:.1f}%")
    m4.metric("All-Time Net R", f"{hi['total_r']:+.1f}R")
    m5.metric("Profit Factor", f"{hi['pf']:.2f}")
    m6.metric("t-Statistic", f"{hi['t_stat']:+.2f}")

    st.markdown("---")
    tab_cone, tab_yr, tab_dist, tab_log = st.tabs([
        f"🎯 Last {lb_n} Trades vs. Monte Carlo",
        "📆 Yearly Breakdown",
        "📊 Return Distribution",
        f"📋 Full Trade Log ({len(df_i):,} trades)"
    ])

    with tab_cone:
        ch1, ch2 = st.columns([3, 2])
        with ch1:
            x = np.arange(1, lb_n + 1)
            fig_c = go.Figure()
            fig_c.add_trace(go.Scatter(x=x, y=hi["p95"], name="95th %ile (Hot)", line=dict(color="rgba(74,222,128,0.45)", dash="dot")))
            fig_c.add_trace(go.Scatter(x=x, y=hi["p05"], name="5th %ile (Cold)", fill="tonexty", fillcolor="rgba(148,163,184,0.12)", line=dict(color="rgba(248,113,113,0.45)", dash="dot")))
            fig_c.add_trace(go.Scatter(x=x, y=hi["p50"], name="Expected Median", line=dict(color="#94a3b8", dash="dash")))
            fig_c.add_trace(go.Scatter(x=x, y=rec_df["cum_r"], name=f"Actual Last {lb_n}", line=dict(color="#f97316", width=3)))
            fig_c.update_layout(title=f"{inspect} — Last {lb_n} Trades vs. 2,000-Path Bootstrap Cone", template="plotly_dark", height=380, hovermode="x unified")
            st.plotly_chart(fig_c, width="stretch")
        with ch2:
            fig_b = go.Figure(go.Bar(x=rec_df["#"], y=rec_df["r_val"], marker_color=["#4ade80" if r > 0 else "#f87171" for r in rec_df["r_val"]]))
            fig_b.update_layout(title=f"Trade-by-Trade R (Last {lb_n})", template="plotly_dark", height=380)
            st.plotly_chart(fig_b, width="stretch")

    with tab_yr:
        df_i["Year"] = df_i["dt"].dt.year
        yr = df_i.groupby("Year").agg(
            Trades=("r_val", "count"),
            Win_Rate=("r_val", lambda s: (s > 0).mean() * 100),
            Avg_R=("r_val", "mean"),
            Total_R=("r_val", "sum"),
        ).reset_index()
        fig_yr = go.Figure(go.Bar(x=yr["Year"], y=yr["Total_R"], marker_color=["#4ade80" if v > 0 else "#f87171" for v in yr["Total_R"]]))
        fig_yr.update_layout(title=f"{inspect} — Annual Net R", template="plotly_dark", height=340)
        st.plotly_chart(fig_yr, width="stretch")
        st.dataframe(yr.style.format({"Win_Rate": "{:.1f}%", "Avg_R": "{:+.3f}R", "Total_R": "{:+.1f}R"}), width="stretch", hide_index=True)

    with tab_dist:
        fig_h = px.histogram(df_i, x="r_val", nbins=40, color_discrete_sequence=["#f97316"], title=f"{inspect} — R-Multiple Distribution")
        fig_h.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
        fig_h.update_layout(template="plotly_dark", height=380, xaxis_title="Trade Net R", yaxis_title="Frequency")
        st.plotly_chart(fig_h, width="stretch")

    with tab_log:
        df_log = df_i.copy()
        df_log["Trade #"] = np.arange(1, len(df_log) + 1)
        df_log["Cumulative R"] = df_log["r_val"].cumsum()
        df_log = df_log[["Trade #", "dt", "r_val", "Cumulative R"]].rename(columns={"dt": "Date", "r_val": "Net R"})
        st.dataframe(df_log.iloc[::-1], width="stretch", hide_index=True, height=450)


# ==============================================================================
# PAGE 3: TORTURE & KILL TESTS ("HOW WE TRIED TO BREAK IT")
# ==============================================================================
elif page == "🛡️ Torture & Kill Tests":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">🛡️ Torture & Kill-Test Audit</div>
        <div class="hero-sub">Every adversarial stress test thrown at the active portfolio — outlier deletion, walk-forward splits, harsh friction, and overlap correlation.</div>
    </div>
    """, unsafe_allow_html=True)

    daily_r = port["Portfolio_R"]
    top_1pct = max(1, int(len(daily_r) * 0.01))
    m_keys = pd.Series([f"{d.year}-{d.month:02d}" for d in daily_r.index], index=daily_r.index)
    monthly_r = daily_r.groupby(m_keys).sum()

    tests = [
        eval_daily_r_metrics(daily_r, "0. Baseline (Harsh Fixed Friction)"),
        eval_daily_r_metrics(daily_r.drop(index=daily_r.nlargest(top_1pct).index), f"1. Outlier Kill: Drop Best 1% Days (-{top_1pct} days)"),
        eval_daily_r_metrics(daily_r[~m_keys.isin(set(monthly_r.nlargest(1).index))], "2. Outlier Kill: Drop Best 1 Month"),
        eval_daily_r_metrics(daily_r[~m_keys.isin(set(monthly_r.nlargest(3).index))], "3. Outlier Kill: Drop Best 3 Months"),
        eval_daily_r_metrics(daily_r[[d.year <= 2020 for d in daily_r.index]], "4a. Walk-Forward: First Half (2016–2020)"),
        eval_daily_r_metrics(daily_r[[d.year >= 2021 for d in daily_r.index]], "4b. Walk-Forward: Second Half (2021–2026)"),
    ]
    test_df = pd.DataFrame([t for t in tests if t is not None])

    def style_verdict(val):
        if val == "PASS": return "background-color: #14532d; color: #4ade80; font-weight: bold;"
        if val == "WATCH": return "background-color: #713f12; color: #facc15; font-weight: bold;"
        return "background-color: #7f1d1d; color: #f87171; font-weight: bold;"

    st.subheader("1. Outlier Deletion & Walk-Forward Survival Matrix (@ 0.50% Risk/Trade)")
    st.dataframe(test_df.style.map(style_verdict, subset=["Verdict"]), width="stretch", hide_index=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("2. Sparsity Illusion Check (Active-Day Overlap)")
        st.caption("Checks correlation *only* on days where both sleeves traded simultaneously (N ≥ 25 overlap days).")
        cond_pairs = []
        for i in range(len(active_names)):
            for j in range(i + 1, len(active_names)):
                s1, s2 = active_names[i], active_names[j]
                both = (port[s1] != 0) & (port[s2] != 0)
                n_both = int(both.sum())
                if n_both >= 25:
                    rho = port.loc[both, s1].corr(port.loc[both, s2])
                    if abs(rho) >= 0.25:
                        cond_pairs.append({"Pair": f"{s1} × {s2}", "Overlap Days": n_both, "Active-Day Corr": round(rho, 2)})
        if cond_pairs:
            st.dataframe(pd.DataFrame(cond_pairs).sort_values("Active-Day Corr", ascending=False), width="stretch", hide_index=True)
        else:
            st.success("✅ CLEAN: Zero sleeve pairs exceeded |ρ| ≥ 0.25 even on overlapping active trading days.")

    with col_b:
        st.subheader("3. Top 10 Worst Historical Days")
        st.caption("Exact stress days where multiple sleeves took losses simultaneously.")
        worst = daily_r.nsmallest(10)
        w_rows = []
        for d, val in worst.items():
            losers = [s for s in active_names if port.loc[d, s] < 0]
            w_rows.append({"Date": d.strftime("%Y-%m-%d"), "Day Net R": round(val, 2), "Losing Sleeves": len(losers), "Culprits": ", ".join(losers)})
        st.dataframe(pd.DataFrame(w_rows), width="stretch", hide_index=True)


# ==============================================================================
# PAGE 4: PROP FIRM SIMULATOR
# ==============================================================================
elif page == "🏦 Prop Firm Simulator":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">🏦 Prop Firm Evaluation & Survival Simulator</div>
        <div class="hero-sub">2,000-path Monte Carlo pass/fail probability and drawdown survival modeling for your active sleeves.</div>
    </div>
    """, unsafe_allow_html=True)

    c_pre, c_t, c_dd, c_dl = st.columns([2, 1, 1, 1])
    preset_name = c_pre.selectbox("Account Preset", list(PROP_PRESETS.keys()))
    p = PROP_PRESETS[preset_name]
    target_usd = c_t.number_input("Profit Target ($)", value=p["target"], step=500)
    max_dd_usd = c_dd.number_input("Max Drawdown ($)", value=p["max_dd"], step=250)
    daily_loss_usd = c_dl.number_input("Daily Loss Limit ($)", value=p["daily_loss"], step=250)

    pass_p, fail_p, med_d = run_prop_sim(port["Portfolio_R"].values, risk_usd, target_usd, max_dd_usd, daily_loss_usd)

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Pass Probability", f"{pass_p:.1f}%")
    p2.metric("Blow-up Risk", f"{fail_p:.1f}%")
    p3.metric("Median Days to Pass", f"{med_d:.0f} days" if not np.isnan(med_d) else "N/A")
    p4.metric("Risk / Trade", f"${risk_usd:,}")
    p5.metric("Worst Historical Day", f"${port['Portfolio_R'].min() * risk_usd:,.0f}")

    st.markdown("---")
    st.subheader("Risk Sizing Sweep (Same Ruleset)")
    sweep_rows = []
    for r_test in [100, 150, 200, 250, 300, 400, 500]:
        pp, fp, md = run_prop_sim(port["Portfolio_R"].values, r_test, target_usd, max_dd_usd, daily_loss_usd, n_sims=1000)
        sweep_rows.append({
            "Risk / Trade ($)": f"${r_test}",
            "Pass Rate %": round(pp, 1),
            "Fail Rate %": round(fp, 1),
            "Median Days": round(md, 0) if not np.isnan(md) else None,
            "Worst Hist Day ($)": f"${port['Portfolio_R'].min() * r_test:,.0f}",
        })
    st.dataframe(pd.DataFrame(sweep_rows), width="stretch", hide_index=True)