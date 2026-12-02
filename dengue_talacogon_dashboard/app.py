"""
Dengue Case Forecasting and Early Warning Dashboard - Talacogon, Agusan del Sur
Run:  streamlit run app.py

Pages (same as the six figures in the proposal, Section 7):
  1 Data Exploration | 2 Data Mining Analysis | 3 Interactive Visualization
  4 Interpretation and Insights | 5 Decision Support | 6 Reporting
Unique feature (page 5): Rain Countdown + What-If Response Planner
"""
import calendar

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import common as C
import rules as R

st.set_page_config(page_title="Talacogon Dengue Early Warning", page_icon="🦟", layout="wide")


# ------------------------------------------------------------------ small helpers
def show(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=45, b=10),
                      legend=dict(orientation="h", y=-0.2))
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)


def table(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True)


def month_name(m):
    return calendar.month_abbr[int(m)]


def note(text):
    st.markdown(f"> **What this means:** {text}")


# ------------------------------------------------------------------ data
df_all = C.load_data()
M_full = C.full_weekly()
LAG, LAG_CORR, LAG_TABLE = C.best_lag(M_full)
ALL_YEARS = sorted(int(y) for y in df_all["year"].unique())

# ------------------------------------------------------------------ sidebar (left menu)
st.sidebar.title("🦟 Menu")
PAGES = [
    "1. Data Exploration",
    "2. Data Mining Analysis",
    "3. Interactive Visualization",
    "4. Interpretation and Insights",
    "5. Decision Support",
    "6. Reporting",
]
page = st.sidebar.radio("Go to page", PAGES)
THR = st.sidebar.slider("Alert threshold (z-score)", 0.5, 3.0, 1.5, 0.1,
                        help="Alert starts at this z-score. Watch = half of it. Epidemic = double.")
st.sidebar.caption("Normal < Watch < Alert < Epidemic. A lower threshold gives earlier but more alerts.")
st.sidebar.info("Data in this demo is SYNTHETIC. Replace dengue_talacogon.csv with the real "
                "aggregated data from the Municipal Health Office and PAGASA.")

CH = C.endemic_channel(M_full, THR)
CURRENT_LEVEL = CH["level"].iloc[-1]

# ------------------------------------------------------------------ top bar (shared filters)
st.title("Dengue Early Warning Dashboard - Talacogon, Agusan del Sur")
bar = st.columns([2.2, 2.2, 2.2, 1.6, 1.4])
sel_years = bar[0].multiselect("Year", ALL_YEARS, default=ALL_YEARS) or ALL_YEARS
sel_months = bar[1].multiselect("Month", list(range(1, 13)), default=list(range(1, 13)),
                                format_func=month_name) or list(range(1, 13))
sel_brgy = bar[2].selectbox("Barangay", ["All (municipal total)"] + C.BARANGAYS)
bar[3].markdown(R.badge_html(CURRENT_LEVEL, f"week of {CH.index[-1]:%d %b %Y}"), unsafe_allow_html=True)

df_f = C.filter_df(df_all, sel_years, sel_months, sel_brgy)
df_ym = C.filter_df(df_all, sel_years, sel_months, "All")
bar[4].download_button("⬇ Download data", df_f.drop(columns=["week_start"]).to_csv(index=False).encode("utf-8"),
                       file_name="dengue_talacogon_filtered.csv", mime="text/csv")

if df_f.empty:
    st.warning("No data for these filters. Please choose other years or months.")
    st.stop()
W = C.weekly(df_f)
st.divider()


# ================================================================== PAGE 1
def page_exploration():
    st.header("1. Data Exploration")
    miss = int(df_f.isna().sum().sum())
    cells = df_f.shape[0] * (df_f.shape[1] - 1)
    c = st.columns(4)
    c[0].metric("Total cases", f"{int(W['cases'].sum()):,}")
    c[1].metric("Weeks covered", f"{len(W):,}")
    c[2].metric("Barangays", df_f["barangay"].nunique())
    c[3].metric("Missing values", f"{miss:,}", f"{miss / cells * 100:.2f}% of cells", delta_color="off")

    left, right = st.columns(2)
    with left:
        fig = px.line(W.reset_index(), x="week_start", y="cases", title="Weekly dengue cases",
                      labels={"week_start": "Week", "cases": "Cases"})
        show(fig)
    with right:
        by_b = df_ym.groupby("barangay")["suspected_cases"].sum().sort_values().reset_index()
        fig = px.bar(by_b, x="suspected_cases", y="barangay", orientation="h",
                     title="Cases by barangay", labels={"suspected_cases": "Cases", "barangay": ""})
        show(fig)

    left, right = st.columns(2)
    with left:
        ages = pd.DataFrame({"Age group": list(C.AGE_COLS.values()),
                             "Cases": [int(W[k].sum()) for k in C.AGE_COLS]})
        fig = px.bar(ages, x="Age group", y="Cases", title="Cases by age group")
        show(fig, 320)
    with right:
        fig = go.Figure(go.Pie(labels=["Male", "Female"],
                               values=[int(W["male_cases"].sum()), int(W["female_cases"].sum())], hole=0.5))
        fig.update_layout(title="Cases by sex")
        show(fig, 320)

    left, right = st.columns(2)
    with left:
        fig = px.bar(W.reset_index(), x="week_start", y="rainfall_mm", title="Weekly rainfall (mm)",
                     labels={"week_start": "Week", "rainfall_mm": "Rainfall (mm)"})
        show(fig, 320)
    with right:
        mv = (df_f.drop(columns=["week_start"]).isna().mean() * 100)
        mv = mv[mv > 0].sort_values(ascending=False).reset_index()
        mv.columns = ["Column", "Missing (%)"]
        if mv.empty:
            st.success("No missing values in the selected data.")
        else:
            fig = px.bar(mv, x="Column", y="Missing (%)", title="Missing values by column (%)")
            show(fig, 320)

    st.subheader("Summary statistics")
    cols = ["cases", "rainfall_mm", "rainy_days", "mean_temp_c", "humidity_pct", "reporting_delay_days"]
    st.dataframe(W[cols].describe().T.round(2))
    st.markdown("**Data quality notes**")
    st.markdown(
        f"- The data covers {W.index.min():%d %b %Y} to {W.index.max():%d %b %Y} ({len(W)} weeks).\n"
        f"- Climate and reporting-delay columns can have gaps. Gaps are filled by interpolation only for forecasting.\n"
        "- Only aggregated counts are used. No names or addresses are stored (RA 10173)."
    )
    note("Check this page first. If many values are missing or weeks are skipped, the forecasts on page 2 are less reliable.")


# ================================================================== PAGE 2
def page_mining():
    st.header("2. Data Mining Analysis")
    st.caption("Models use the full municipal weekly series. The year, month and barangay filters do not change this page.")
    c = st.columns(4)
    model = c[0].selectbox("Forecast model", C.MODELS)
    horizon = c[1].slider("Forecast horizon (weeks)", 4, 26, 12)
    holdout = c[2].slider("Test period (weeks)", 8, 26, 12, help="The last weeks are hidden from the model and used to test it.")
    surge_pct = c[3].select_slider("Surge week = top", options=[0.85, 0.90, 0.95], value=0.90,
                                   format_func=lambda v: f"{int(round((1 - v) * 100))}% of weeks")

    # --- rainfall lag
    st.subheader("Rainfall and cases: how many weeks later?")
    lt = LAG_TABLE.copy()
    lt["Best"] = np.where(lt["lag_weeks"] == LAG, "Best lag", "Other")
    fig = px.bar(lt, x="lag_weeks", y="correlation", color="Best",
                 color_discrete_map={"Best lag": "#c62828", "Other": "#90a4ae"},
                 title="Correlation of cases with rainfall of earlier weeks",
                 labels={"lag_weeks": "Weeks after the rain", "correlation": "Correlation"})
    show(fig, 320)
    note(f"Cases are most linked to rainfall {LAG} week(s) earlier (correlation {LAG_CORR:.2f}). This sets the warning lead time.")

    # --- forecast
    st.subheader("Forecast")
    with st.spinner("Fitting the model..."):
        fc, info = C.run_forecast(M_full, model, horizon, LAG)
    if info["note"]:
        st.warning(info["note"])
    hist = M_full.iloc[-52:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist["cases"], name="Actual cases", mode="lines"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["upper"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["lower"], mode="lines", line=dict(width=0), fill="tonexty",
                             name="95% range", fillcolor="rgba(239,108,0,0.2)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.index, y=fc["forecast"], name="Forecast", mode="lines+markers",
                             line=dict(color="#ef6c00")))
    fig.update_layout(title=f"Forecast for the next {horizon} weeks ({info['model_used']})")
    show(fig)
    if "ljung_p" in info:
        ok = "no strong leftover pattern" if info["ljung_p"] > 0.05 else "some pattern is left in the errors"
        st.caption(f"Ljung-Box test of residuals: p = {info['ljung_p']:.3f} ({ok}).")

    # --- model comparison
    st.subheader("Model comparison (test on the last weeks)")
    with st.spinner("Testing models..."):
        comp = C.evaluate_models(M_full, LAG, holdout)
    table(comp)
    note("A smaller MAE, RMSE and MAPE means a better fit on the test weeks. The model at the top is the best by RMSE. "
         "If 'Ran as' shows the baseline, that model could not run and the baseline was used instead.")

    # --- endemic channel
    st.subheader("Cases against the endemic channel (early warning)")
    ch = CH
    iso = C.isolation_flags(M_full)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ch.index, y=ch["alert_limit"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ch.index, y=ch["mu"], mode="lines", line=dict(width=0), fill="tonexty",
                             name="Usual range (up to alert limit)", fillcolor="rgba(46,125,50,0.15)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ch.index, y=ch["cases"], name="Cases", mode="lines", line=dict(color="#1f4e79")))
    fig.add_trace(go.Scatter(x=ch.index, y=ch["alert_limit"], name="Alert limit", mode="lines",
                             line=dict(color="#ef6c00", dash="dash")))
    for lvl in ["Alert", "Epidemic"]:
        pts = ch[ch["level"] == lvl]
        fig.add_trace(go.Scatter(x=pts.index, y=pts["cases"], mode="markers", name=lvl,
                                 marker=dict(color=R.COLORS[lvl], size=9)))
    pts = M_full[iso]
    fig.add_trace(go.Scatter(x=pts.index, y=pts["cases"], mode="markers", name="Isolation Forest flag",
                             marker=dict(symbol="x", color="#6a1b9a", size=8)))
    fig.update_layout(title="Weekly cases, alert limit and flagged weeks")
    show(fig, 420)

    ev = C.alert_evaluation(ch, surge_pct)
    st.markdown("**Alert evaluation against past surge weeks**")
    table(pd.DataFrame([ev]))
    note(f"Sensitivity is the share of surge weeks that had an alert. PPV is the share of alerts that were real surges. "
         f"Isolation Forest flagged {int(iso.sum())} unusual weeks as a second opinion. Move the threshold in the left menu to see the trade-off.")


# ================================================================== PAGE 3
def page_visual():
    st.header("3. Interactive Visualization")
    base = C.filter_df(df_all, ALL_YEARS, range(1, 13), sel_brgy)
    t1, t2, t3 = st.tabs(["Heatmap", "Drill-down", "Compare"])

    with t1:
        hm = base.pivot_table(index="year", columns="epi_week", values="suspected_cases", aggfunc="sum")
        fig = px.imshow(hm, aspect="auto", color_continuous_scale="YlOrRd",
                        labels=dict(x="Epidemiological week", y="Year", color="Cases"),
                        title="Cases by year and week")
        fig.update_yaxes(dtick=1)
        show(fig, 350)
        note("Dark cells are weeks with many cases. A dark band at the same weeks every year shows the usual season.")

    with t2:
        level = st.radio("Drill-down level", ["Year", "Month", "Week"], horizontal=True)
        if level == "Year":
            yr = base.groupby("year")["suspected_cases"].sum().reset_index()
            fig = px.bar(yr, x="year", y="suspected_cases", title="Cases per year",
                         labels={"suspected_cases": "Cases"})
            fig.update_xaxes(dtick=1)
            show(fig, 330)
        else:
            y = st.selectbox("Year", ALL_YEARS, index=len(ALL_YEARS) - 1, key="dd_year")
            by = base[base["year"] == y]
            if level == "Month":
                mo = by.groupby("month")["suspected_cases"].sum().reindex(range(1, 13), fill_value=0).reset_index()
                mo["Month"] = mo["month"].map(month_name)
                fig = px.bar(mo, x="Month", y="suspected_cases", title=f"Cases per month in {y}",
                             labels={"suspected_cases": "Cases"})
                show(fig, 330)
            else:
                m_ = st.selectbox("Month", list(range(1, 13)), format_func=month_name, key="dd_month")
                wk = C.weekly(by[by["month"] == m_]) if (by["month"] == m_).any() else None
                if wk is None or wk.empty:
                    st.info("No weeks for this month.")
                else:
                    fig = px.bar(wk.reset_index(), x="week_start", y="cases", title=f"Cases per week, {month_name(m_)} {y}",
                                 labels={"week_start": "Week", "cases": "Cases"})
                    show(fig, 330)

    with t3:
        mode = st.radio("Comparison mode", ["Year vs year", "Barangay vs barangay", "Rainfall vs cases"], horizontal=True)
        if mode == "Year vs year":
            ys = st.multiselect("Years to compare", ALL_YEARS, default=ALL_YEARS[-2:])
            if ys:
                parts = []
                for y in ys:
                    wy = C.weekly(base[base["year"] == y])
                    parts.append(pd.DataFrame({"Epi week": wy["epi_week"].to_numpy(),
                                               "Cases": wy["cases"].to_numpy(), "Year": str(y)}))
                fig = px.line(pd.concat(parts), x="Epi week", y="Cases", color="Year",
                              title=f"Weekly cases by year ({sel_brgy})")
                show(fig)
        elif mode == "Barangay vs barangay":
            bs = st.multiselect("Barangays (up to 4)", C.BARANGAYS, default=C.BARANGAYS[:3], max_selections=4)
            if bs:
                sub = C.filter_df(df_all, sel_years, sel_months, "All")
                sub = sub[sub["barangay"].isin(bs)].copy()
                sub["Month"] = sub["week_start"].dt.to_period("M").dt.to_timestamp()
                mo = sub.groupby(["Month", "barangay"])["case_rate_per_1000"].sum().reset_index()
                fig = px.line(mo, x="Month", y="case_rate_per_1000", color="barangay",
                              title="Monthly cases per 1,000 residents",
                              labels={"case_rate_per_1000": "Cases per 1,000"})
                show(fig)
        else:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=W.index, y=W["rainfall_mm"], name="Rainfall (mm)", marker_color="#90caf9"))
            fig.add_trace(go.Scatter(x=W.index, y=W["cases"], name="Cases", yaxis="y2",
                                     mode="lines", line=dict(color="#c62828")))
            fig.update_layout(title="Rainfall and cases together",
                              yaxis=dict(title="Rainfall (mm)"),
                              yaxis2=dict(title="Cases", overlaying="y", side="right"))
            show(fig)
            note(f"Look for red peaks that follow blue rain bars by about {LAG} weeks.")


# ================================================================== PAGE 4
def page_insights():
    st.header("4. Interpretation and Insights")
    lo, hi = st.select_slider("Period", options=ALL_YEARS, value=(ALL_YEARS[0], ALL_YEARS[-1]))
    dfp = df_all[(df_all["year"] >= lo) & (df_all["year"] <= hi)]
    if sel_brgy != "All (municipal total)":
        st.caption("Insights use all barangays, so the barangay comparison makes sense.")
    st.subheader(f"What the data says, {lo} to {hi}")
    for line in C.insights(dfp, LAG, LAG_CORR):
        st.markdown(f"- {line}")

    wp = C.weekly(dfp)
    mo = wp.groupby(["year", "month"])["cases"].sum().groupby("month").mean().reindex(range(1, 13), fill_value=0)
    d = pd.DataFrame({"Month": [month_name(i) for i in mo.index], "Average cases": mo.to_numpy().round(1)})
    fig = px.bar(d, x="Month", y="Average cases", title="Average cases per month (season shape)")
    show(fig, 320)
    st.info("These are patterns in the data. They show links, not proof of cause. "
            "Use them together with the local knowledge of health workers.")


# ================================================================== PAGE 5
def page_decision():
    st.header("5. Decision Support")
    top = st.columns(3)
    recent = list(CH.index[-26:][::-1])
    as_of = top[0].selectbox("As of week", recent, format_func=lambda d: f"{d:%d %b %Y}")
    preview = top[1].selectbox("Preview actions for level", ["Current level"] + R.LEVELS)
    horizon = top[2].slider("Forecast weeks", 4, 12, 8)

    level = CH.loc[as_of, "level"]
    shown = level if preview == "Current level" else preview
    left, right = st.columns([1, 2])
    with left:
        st.markdown(R.badge_html(level, f"week of {as_of:%d %b %Y}"), unsafe_allow_html=True)
        st.caption(f"Cases that week: {int(CH.loc[as_of, 'cases'])}   Usual: {CH.loc[as_of, 'mu']:.1f}   "
                   f"Alert limit: {CH.loc[as_of, 'alert_limit']:.1f}")
    with right:
        st.markdown(f"**Recommended actions for level: {shown}**")
        for a in R.ACTIONS[shown]:
            st.markdown(f"- {a}")
    st.caption("Actions are suggestions. The Municipal Health Office, MDRRMC and Mayor decide.")

    # --- expected cases
    fc, info = C.run_forecast(M_full, C.MODELS[0], horizon, LAG)
    if info["note"]:
        st.warning(info["note"])
    levels = C.expected_levels(M_full, fc.index, fc["forecast"].to_numpy(), THR)
    ftab = pd.DataFrame({"Week starting": fc.index.strftime("%d %b %Y"),
                         "Expected cases": fc["forecast"].round(1).to_numpy(),
                         "Range (95%)": [f"{lo:.0f} to {hi:.0f}" for lo, hi in zip(fc["lower"], fc["upper"])],
                         "Expected level": levels})
    st.subheader("Expected cases in the coming weeks")
    table(ftab)

    # --- priority barangays
    st.subheader("Priority barangays")
    pr = C.barangay_priority(df_all)
    if sel_brgy != "All (municipal total)":
        pr = pr[pr["barangay"] == sel_brgy]
    table(pr.head(8))
    note("Score = 60% recent case rate (last 4 weeks) + 40% years with high rates. Start vector control at the top of the list.")

    # ============ UNIQUE FEATURE ============
    st.divider()
    st.subheader("⭐ Rain Countdown and What-If Response Planner")
    st.caption("Unique feature. It turns the rainfall lag into a clear countdown and lets officials test a response plan before they spend supplies.")

    pct = st.slider("A 'heavy-rain week' is in the top ... % of weeks", 5, 30, 15)
    cd = C.rain_countdown(M_full, LAG, 100 - pct)
    box = {"coming": st.warning, "now": st.error, "passed": st.success, "none": st.info}[cd["status"]]
    box(cd["message"])
    if cd["status"] != "none":
        k = st.columns(4)
        k[0].metric("Heavy-rain limit", f"{cd['threshold_mm']:.0f} mm/week")
        k[1].metric("Usual delay to rise", f"{cd['lag']} weeks")
        k[2].metric("Rise window", f"{cd['window_start']:%d %b} to {cd['window_end']:%d %b}")
        if cd["episodes"]:
            k[3].metric("Past rain episodes followed by a rise",
                        f"{cd['hit_rate'] * 100:.0f}%", f"{cd['hits']} of {cd['episodes']}", delta_color="off")
        st.caption("A 'rise' means the average cases in the window were at least 20% higher than the 4 weeks around the rain. "
                   "This hit rate comes from the data, so use the countdown as a hint, not a promise.")

    st.markdown("**What-if planner (planning assumptions, not results)**")
    w = st.columns(4)
    extra = w[0].slider("Extra clean-up drives per week", 0, 10, 3)
    fog = w[1].checkbox("Targeted fogging in hotspots", value=False)
    eff_d = w[2].slider("Assumed cut per drive (%)", 0.0, 10.0, 3.0, 0.5) / 100
    eff_f = w[3].slider("Assumed cut from fogging (%)", 0.0, 30.0, 10.0, 1.0) / 100
    wi = C.what_if(fc, extra, fog, eff_d, eff_f)
    avoided = float(wi["baseline"].sum() - wi["with_response"].sum())
    hosp_ratio = float(M_full["hospitalized"].sum() / max(M_full["cases"].sum(), 1))
    m = st.columns(4)
    m[0].metric("Expected cases (no extra action)", f"{wi['baseline'].sum():.0f}")
    m[1].metric("Expected cases (with plan)", f"{wi['with_response'].sum():.0f}")
    m[2].metric("Cases avoided", f"{avoided:.0f}")
    m[3].metric("Hospital stays avoided", f"{avoided * hosp_ratio:.1f}", f"{hosp_ratio * 100:.0f}% of cases are hospitalized", delta_color="off")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=wi.index, y=wi["baseline"], name="No extra action", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=wi.index, y=wi["with_response"], name="With plan", mode="lines+markers",
                             line=dict(color="#2e7d32")))
    fig.update_layout(title="Expected weekly cases: with and without the plan")
    show(fig, 320)
    st.caption(f"Total cut used: {wi.attrs.get('reduction', 0) * 100:.0f}% (maximum 50%), starting one week after the action. "
               "The percentages are assumptions that the health office can change. They are not measured from this data.")


# ================================================================== PAGE 6
def page_reporting():
    st.header("6. Reporting")
    c = st.columns(3)
    rtype = c[0].selectbox("Report type", ["Weekly situation summary", "Forecast and alert report", "Barangay priority report"])
    years = c[1].multiselect("Period (years)", ALL_YEARS, default=ALL_YEARS[-1:]) or ALL_YEARS[-1:]
    brgy = c[2].selectbox("Barangay", ["All (municipal total)"] + C.BARANGAYS, key="rep_brgy")
    fc, info = C.run_forecast(M_full, C.MODELS[0], 8, LAG)
    rep = C.build_report(df_all, M_full, rtype, sorted(years), brgy, fc, THR, LAG, info["model_used"])

    st.subheader("Report preview")
    st.markdown(f"**{rep['title']}**")
    for ln in rep["lines"]:
        st.markdown(f"- {ln}")
    table(rep["table"])
    st.caption(rep["disclaimer"])

    d = st.columns(3)
    d[0].download_button("⬇ Excel report", C.to_excel_bytes(rep), file_name="dengue_report.xlsx",
                         mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d[1].download_button("⬇ PDF report", C.to_pdf_bytes(rep), file_name="dengue_report.pdf", mime="application/pdf")
    d[2].download_button("⬇ Table (CSV)", rep["table"].to_csv(index=False).encode("utf-8"),
                         file_name="dengue_report_table.csv", mime="text/csv")


# ------------------------------------------------------------------ router
{
    PAGES[0]: page_exploration,
    PAGES[1]: page_mining,
    PAGES[2]: page_visual,
    PAGES[3]: page_insights,
    PAGES[4]: page_decision,
    PAGES[5]: page_reporting,
}[page]()
