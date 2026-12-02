"""
common.py
All the data work for the dashboard: loading, weekly totals, rainfall lag,
forecast models, endemic channel (alerts), priority barangays,
the Rain Countdown + What-If feature, and the report builders.
"""
import io
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

import rules

try:  # lets the logic be tested even without Streamlit installed
    import streamlit as st
    cache_data = st.cache_data
except Exception:  # pragma: no cover
    def cache_data(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f

DATA_FILE = Path(__file__).parent / "dengue_talacogon.csv"
BARANGAYS = [  # the 16 barangays of Talacogon, Agusan del Sur (PSA PSGC list)
    "Buena Gracia", "Causwagan", "Culi", "Del Monte", "Desamparados", "Labnig",
    "Sabang Gibung", "San Agustin", "San Isidro", "San Nicolas", "Zamora",
    "Zillovia", "La Flora", "Maharlika", "Marbon", "Batucan",
]
AGE_COLS = {
    "age_0_4": "0-4", "age_5_14": "5-14", "age_15_24": "15-24",
    "age_25_59": "25-59", "age_60_plus": "60+",
}
SUM_COLS = [
    "population", "suspected_cases", "confirmed_cases", "deaths", "hospitalized",
    "age_0_4", "age_5_14", "age_15_24", "age_25_59", "age_60_plus",
    "male_cases", "female_cases", "cleanup_drives", "info_sessions",
]
MEAN_COLS = ["rainfall_mm", "rainy_days", "mean_temp_c", "humidity_pct", "reporting_delay_days"]
MODELS = ["SARIMAX (rainfall + season)", "Holt-Winters", "Seasonal naive (baseline)"]


# ------------------------------------------------------------------ data
@cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    wk = df["epi_week"].astype(int).astype(str).str.zfill(2)
    df["week_start"] = pd.to_datetime(
        df["year"].astype(int).astype(str) + "-W" + wk + "-1", format="%G-W%V-%u"
    )
    return df


def filter_df(df, years, months, barangay):
    mask = df["year"].isin(list(years)) & df["month"].isin(list(months))
    if barangay and not barangay.startswith("All"):
        mask &= df["barangay"] == barangay
    return df.loc[mask]


def weekly(df: pd.DataFrame, fill: bool = False) -> pd.DataFrame:
    """Add up all barangays in df into one row per week."""
    d = df.copy()
    d["fog"] = (d["fogging_done"] == "Y").astype(int)
    g = d.groupby("week_start")
    out = g[SUM_COLS].sum()
    for c in MEAN_COLS:
        out[c] = g[c].mean()
    out["fogging"] = g["fog"].max()
    out["cases"] = out["suspected_cases"].astype(float)
    out["rate_per_1000"] = out["cases"] / out["population"] * 1000
    if fill:
        out = out.asfreq("7D")
        num = out.select_dtypes("number").columns
        out[num] = out[num].interpolate(limit_direction="both")
    iso = out.index.isocalendar()
    out["year"] = iso["year"].to_numpy().astype(int)
    out["epi_week"] = iso["week"].to_numpy().astype(int)
    out["month"] = out.index.month
    out.index.name = "week_start"
    return out


@cache_data(show_spinner=False)
def full_weekly() -> pd.DataFrame:
    return weekly(load_data(), fill=True)


# ------------------------------------------------------------------ rainfall lag
def lag_table(m: pd.DataFrame, max_lag: int = 12) -> pd.DataFrame:
    rows = []
    for k in range(0, max_lag + 1):
        rows.append((k, m["cases"].corr(m["rainfall_mm"].shift(k))))
    return pd.DataFrame(rows, columns=["lag_weeks", "correlation"])


def best_lag(m: pd.DataFrame, max_lag: int = 12):
    t = lag_table(m, max_lag)
    t1 = t[t["lag_weeks"] >= 1].dropna()
    if t1.empty:
        return 1, 0.0, t
    row = t1.loc[t1["correlation"].idxmax()]
    return int(row["lag_weeks"]), float(row["correlation"]), t


# ------------------------------------------------------------------ forecasting
def _exog_frame(m: pd.DataFrame, horizon: int, lag: int):
    """Rainfall (lagged) + yearly season terms, for history and for the future weeks.
    Future rainfall is not known, so we use the usual rainfall of that week of the year."""
    fut_idx = pd.date_range(m.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="7D")
    clim = m["rainfall_mm"].groupby(m.index.isocalendar()["week"].to_numpy()).mean()
    fut_weeks = fut_idx.isocalendar()["week"].to_numpy()
    fut_rain = pd.Series([clim.get(int(w), m["rainfall_mm"].mean()) for w in fut_weeks], index=fut_idx)
    rain = pd.concat([m["rainfall_mm"], fut_rain])
    ex = pd.DataFrame({"rain_lag": np.log1p(rain.shift(lag))})
    ang = ex.index.dayofyear.to_numpy() / 365.25 * 2 * np.pi
    for k in (1, 2):
        ex[f"sin{k}"] = np.sin(k * ang)
        ex[f"cos{k}"] = np.cos(k * ang)
    return ex, fut_idx


def _sarimax(m, horizon, lag):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.stats.diagnostic import acorr_ljungbox

    y = np.log1p(m["cases"].astype(float))
    ex, fut_idx = _exog_frame(m, horizon, lag)
    n = len(m)
    mod = SARIMAX(y.iloc[lag:].to_numpy(), exog=ex.iloc[lag:n].to_numpy(),
                  order=(1, 0, 1), trend="c")
    res = mod.fit(disp=False, maxiter=300)
    fc = res.get_forecast(steps=horizon, exog=ex.iloc[n:].to_numpy())
    mean = np.asarray(fc.predicted_mean)
    ci = np.asarray(fc.conf_int(alpha=0.05))
    out = pd.DataFrame({"forecast": np.expm1(mean), "lower": np.expm1(ci[:, 0]),
                        "upper": np.expm1(ci[:, 1])}, index=fut_idx).clip(lower=0)
    lb = acorr_ljungbox(np.asarray(res.resid)[1:], lags=[10], return_df=True)
    return out, {"ljung_p": float(lb["lb_pvalue"].iloc[0])}


def _holt_winters(m, horizon, lag):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = np.log1p(m["cases"].astype(float)).to_numpy()
    if len(y) < 110:
        raise ValueError("Holt-Winters needs more than 2 years of weekly data")
    fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                               seasonal_periods=52, initialization_method="estimated").fit()
    fc = np.asarray(fit.forecast(horizon))
    sd = float(np.std(y - np.asarray(fit.fittedvalues)))
    fut_idx = pd.date_range(m.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="7D")
    out = pd.DataFrame({"forecast": np.expm1(fc), "lower": np.expm1(fc - 1.96 * sd),
                        "upper": np.expm1(fc + 1.96 * sd)}, index=fut_idx).clip(lower=0)
    return out, {}


def _seasonal_naive(m, horizon, lag=None):
    y = m["cases"].astype(float).to_numpy()
    n = len(y)
    fut_idx = pd.date_range(m.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="7D")
    vals = []
    for h in range(1, horizon + 1):
        pos = n + h - 1 - 52
        near = [p for p in (pos - 1, pos, pos + 1) if 0 <= p < n]
        vals.append(float(np.mean(y[near])) if near else float(np.mean(y[-8:])))
    diff = y[52:] - y[:-52] if n > 60 else y - y.mean()
    sd = max(float(np.std(diff)), 1.0)
    f = np.array(vals)
    out = pd.DataFrame({"forecast": f, "lower": np.maximum(f - 1.96 * sd, 0),
                        "upper": f + 1.96 * sd}, index=fut_idx)
    return out, {}


@cache_data(show_spinner=False)
def run_forecast(m: pd.DataFrame, model: str, horizon: int, lag: int):
    """Fit on all of m and forecast `horizon` weeks. Returns (table, info).
    If a model cannot run (for example the package is missing), a simple baseline
    is used and the reason is written in info['note']."""
    info = {"model_used": model, "note": ""}
    try:
        if model.startswith("SARIMAX"):
            out, extra = _sarimax(m, horizon, lag)
        elif model.startswith("Holt"):
            out, extra = _holt_winters(m, horizon, lag)
        else:
            out, extra = _seasonal_naive(m, horizon, lag)
        info.update(extra)
        return out, info
    except Exception as exc:  # fall back, never crash the dashboard
        out, _ = _seasonal_naive(m, horizon, lag)
        info["model_used"] = "Seasonal naive (baseline)"
        info["note"] = f"{model} could not run ({type(exc).__name__}: {str(exc)[:90]}). Baseline used."
        return out, info


@cache_data(show_spinner=False)
def evaluate_models(m: pd.DataFrame, lag: int, holdout: int = 12) -> pd.DataFrame:
    """Time-based split: fit on the older weeks, test on the last `holdout` weeks."""
    train, test = m.iloc[:-holdout], m.iloc[-holdout:]
    actual = test["cases"].to_numpy()
    rows = []
    for name in MODELS:
        fc, info = run_forecast(train, name, holdout, lag)
        pred = fc["forecast"].to_numpy()
        err = actual - pred
        mask = actual > 0
        mape = float(np.mean(np.abs(err[mask]) / actual[mask]) * 100) if mask.any() else np.nan
        rows.append({
            "Model": name,
            "MAE": round(float(np.mean(np.abs(err))), 2),
            "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "MAPE (%)": round(mape, 1),
            "Ran as": info["model_used"],
        })
    out = pd.DataFrame(rows)
    return out.sort_values("RMSE").reset_index(drop=True)


# ------------------------------------------------------------------ endemic channel / anomaly
def _week_pivot(m: pd.DataFrame) -> pd.DataFrame:
    iso = m.index.isocalendar()
    d = pd.DataFrame({"cases": m["cases"].to_numpy(),
                      "year": iso["year"].to_numpy(),
                      "week": np.minimum(iso["week"].to_numpy(), 52)})
    return d.pivot_table(index="week", columns="year", values="cases", aggfunc="mean").reindex(range(1, 53))


def _week_stats(piv: pd.DataFrame, week: int, exclude_year=None):
    wks = [((week - 1 + o) % 52) + 1 for o in (-2, -1, 0, 1, 2)]
    cols = [c for c in piv.columns if c != exclude_year]
    vals = piv.loc[wks, cols].to_numpy().ravel()
    vals = vals[~np.isnan(vals)]
    if len(vals) < 3:
        return np.nan, np.nan
    return float(vals.mean()), max(float(vals.std(ddof=1)), 1.0)


def endemic_channel(m: pd.DataFrame, thr: float = 1.5) -> pd.DataFrame:
    """For every week, compare cases with the same weeks (+/- 2) of the OTHER years."""
    piv = _week_pivot(m)
    iso = m.index.isocalendar()
    years = iso["year"].to_numpy()
    weeks = np.minimum(iso["week"].to_numpy(), 52)
    mus, sds = [], []
    for y, w in zip(years, weeks):
        mu, sd = _week_stats(piv, int(w), exclude_year=y)
        mus.append(mu)
        sds.append(sd)
    ch = pd.DataFrame({"cases": m["cases"].to_numpy(), "mu": mus, "sd": sds}, index=m.index)
    ch["z"] = (ch["cases"] - ch["mu"]) / ch["sd"]
    ch["level"] = [rules.level_from_z(z, thr) for z in ch["z"]]
    ch["watch_limit"] = ch["mu"] + thr / 2 * ch["sd"]
    ch["alert_limit"] = ch["mu"] + thr * ch["sd"]
    return ch


def expected_levels(m: pd.DataFrame, fut_index, values, thr: float = 1.5):
    piv = _week_pivot(m)
    iso_w = pd.DatetimeIndex(fut_index).isocalendar()["week"].to_numpy()
    out = []
    for w, v in zip(iso_w, values):
        mu, sd = _week_stats(piv, int(min(w, 52)))
        z = np.nan if np.isnan(mu) else (v - mu) / sd
        out.append(rules.level_from_z(z, thr))
    return out


def isolation_flags(m: pd.DataFrame, contamination: float = 0.05) -> pd.Series:
    from sklearn.ensemble import IsolationForest

    X = pd.DataFrame({
        "cases": m["cases"],
        "change": m["cases"].diff(),
        "rain_lag3": m["rainfall_mm"].shift(3),
    }).fillna(0.0)
    X = (X - X.mean()) / X.std().replace(0, 1)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    return pd.Series(iso.fit_predict(X) == -1, index=m.index, name="isolation_flag")


def alert_evaluation(ch: pd.DataFrame, surge_percentile: float = 0.90) -> dict:
    """How well do Alert/Epidemic flags match past surge weeks?
    Surge week = weekly cases in the top (1 - percentile) of all weeks."""
    valid = ch["z"].notna()
    c = ch.loc[valid]
    surge = c["cases"] >= ch["cases"].quantile(surge_percentile)
    flag = c["level"].isin(["Alert", "Epidemic"])
    tp = int((surge & flag).sum())
    fn = int((surge & ~flag).sum())
    fp = int((~surge & flag).sum())
    tn = int((~surge & ~flag).sum())
    safe = lambda a, b: round(a / b, 3) if b else np.nan
    return {
        "Surge weeks": int(surge.sum()), "Alerts raised": int(flag.sum()),
        "True alerts": tp, "Missed surges": fn, "False alarms": fp,
        "Sensitivity": safe(tp, tp + fn), "Specificity": safe(tn, tn + fp),
        "PPV": safe(tp, tp + fp),
    }


# ------------------------------------------------------------------ priority barangays
def barangay_priority(df: pd.DataFrame, recent_weeks: int = 4) -> pd.DataFrame:
    last = df["week_start"].max()
    recent = df[df["week_start"] > last - pd.Timedelta(weeks=recent_weeks)]
    rec = recent.groupby("barangay").agg(recent_cases=("suspected_cases", "sum"),
                                         population=("population", "max"))
    rec["recent_rate_per_1000"] = rec["recent_cases"] / rec["population"] * 1000
    yr = df.groupby(["year", "barangay"]).agg(c=("suspected_cases", "sum"), p=("population", "max"))
    yr["rate"] = yr["c"] / yr["p"] * 1000
    cut = yr.groupby("year")["rate"].transform(lambda s: s.mean() + s.std())
    surge_years = (yr["rate"] > cut).groupby("barangay").sum()
    rec["surge_years"] = surge_years.reindex(rec.index).fillna(0).astype(int)

    def scale(s):
        rng = s.max() - s.min()
        return (s - s.min()) / rng if rng else s * 0

    rec["priority_score"] = (100 * (0.6 * scale(rec["recent_rate_per_1000"])
                                    + 0.4 * scale(rec["surge_years"]))).round(1)
    rec["recent_rate_per_1000"] = rec["recent_rate_per_1000"].round(2)
    out = rec.sort_values("priority_score", ascending=False).reset_index()
    return out[["barangay", "recent_cases", "recent_rate_per_1000", "surge_years", "priority_score"]]


# ------------------------------------------------------------------ plain-language insights
def insights(df_period: pd.DataFrame, lag: int, lag_corr: float) -> list:
    w = weekly(df_period)
    lines = []
    monthly = w.groupby(["year", "month"])["cases"].sum().groupby("month").mean()
    names = pd.Series(pd.date_range("2021-01-01", periods=12, freq="MS").strftime("%B"), index=range(1, 13))
    top = monthly.sort_values(ascending=False).head(3).index
    lines.append("**Seasonality:** Cases are usually highest in " + ", ".join(names[top]) +
                 ". Plan clean-up drives and information campaigns before these months.")
    wk = w.groupby("epi_week")["cases"].mean().sort_values(ascending=False).head(3).index
    lines.append("**Peak weeks:** The busiest weeks of the year are week " +
                 ", ".join(str(int(x)) for x in sorted(wk)) + ".")
    strength = "strong" if abs(lag_corr) >= 0.5 else "moderate" if abs(lag_corr) >= 0.3 else "weak"
    lines.append(f"**Rainfall:** Cases tend to rise about {lag} week(s) after heavy rain "
                 f"(correlation {lag_corr:.2f}, a {strength} link). This is the warning time after a heavy-rain week.")
    yearly = w.groupby("year")["cases"].sum()
    if len(yearly) >= 2:
        a, b = yearly.iloc[-2], yearly.iloc[-1]
        if a > 0:
            ch = (b - a) / a * 100
            word = "more" if ch >= 0 else "fewer"
            lines.append(f"**Trend:** {int(yearly.index[-1])} has {abs(ch):.0f}% {word} cases than "
                         f"{int(yearly.index[-2])} so far ({int(b)} vs {int(a)} cases).")
    pr = barangay_priority(df_period)
    rep = pr[pr["surge_years"] >= 2]["barangay"].tolist()
    if rep:
        lines.append("**Repeated surges:** " + ", ".join(rep[:6]) +
                     " had high case rates in two or more years. Give them early attention.")
    else:
        lines.append("**Repeated surges:** No barangay had high case rates in two or more years.")
    return lines


# ------------------------------------------------------------------ UNIQUE FEATURE
def rain_countdown(m: pd.DataFrame, lag: int, pct: int = 85) -> dict:
    """Rain Countdown: after a heavy-rain week, how many weeks until cases usually rise?
    Also checks the past: after heavy-rain episodes, how often did cases really rise?"""
    rain = m["rainfall_mm"].to_numpy()
    cases = m["cases"].to_numpy()
    thr = float(np.percentile(rain, pct))
    heavy = np.where(rain >= thr)[0]
    episodes, last = [], -99
    for i in heavy:
        if i - last > 2:
            episodes.append(int(i))
        last = i
    hits, n = 0, 0
    for i in episodes:
        if i - 3 < 0 or i + lag + 1 >= len(m):
            continue
        before = cases[i - 3:i + 1].mean()
        after = cases[i + lag - 1:i + lag + 2].mean()
        n += 1
        hits += int(after >= before * 1.2)
    hit_rate = hits / n if n else np.nan
    i_last = int(heavy[-1]) if len(heavy) else None
    out = {"threshold_mm": thr, "episodes": n, "hits": hits, "hit_rate": hit_rate, "lag": lag}
    if i_last is None:
        out.update(status="none", message="No heavy-rain week found in the data.")
        return out
    since = len(m) - 1 - i_last
    d_last = m.index[i_last]
    out.update(last_heavy_date=d_last, last_heavy_mm=float(rain[i_last]), weeks_since=since,
               window_start=d_last + pd.Timedelta(weeks=max(lag - 1, 0)),
               window_end=d_last + pd.Timedelta(weeks=lag + 1))
    if since < lag - 1:
        wait = lag - since
        out.update(status="coming",
                   message=f"Heavy rain ({rain[i_last]:.0f} mm) fell {since} week(s) ago. "
                           f"Cases usually rise about {lag} weeks after heavy rain, so expect a rise in about {wait} week(s). "
                           f"Start clean-up drives now.")
    elif since <= lag + 1:
        out.update(status="now",
                   message=f"Heavy rain ({rain[i_last]:.0f} mm) fell {since} week(s) ago. "
                           f"We are inside the usual rise window now. Watch the weekly count closely.")
    else:
        out.update(status="passed",
                   message=f"The last heavy-rain week was {since} weeks ago ({rain[i_last]:.0f} mm). "
                           f"The usual rise window has passed. No new rain trigger right now.")
    return out


def what_if(fc: pd.DataFrame, extra_drives: int, fogging: bool,
            eff_drive: float, eff_fog: float, cap: float = 0.5) -> pd.DataFrame:
    """Planning tool. Effects are ASSUMPTIONS typed by the user, not results from the data.
    The effect starts one week after the action."""
    reduction = min(cap, extra_drives * eff_drive + (eff_fog if fogging else 0.0))
    base = fc["forecast"].to_numpy()
    factor = np.ones(len(base))
    factor[1:] = 1 - reduction
    out = pd.DataFrame({"baseline": base, "with_response": base * factor}, index=fc.index)
    out.attrs["reduction"] = reduction
    return out


# ------------------------------------------------------------------ reports
def build_report(df_all, m_full, report_type, years, barangay, fc, thr, lag, model_used):
    ch = endemic_channel(m_full, thr)
    level = ch["level"].iloc[-1]
    d = filter_df(df_all, years, range(1, 13), barangay)
    scope = barangay if barangay and not barangay.startswith("All") else "Municipal total"
    period = f"{min(years)}-{max(years)}" if len(years) > 1 else str(years[0])
    head = [f"Place: Talacogon, Agusan del Sur ({scope})", f"Period: {period}",
            f"Current alert level (municipal): {level}"]
    note = ("Prepared from SYNTHETIC demo data. Forecasts are estimates and support, "
            "but do not replace, official surveillance and outbreak declarations.")
    if report_type == "Weekly situation summary":
        w = weekly(d)
        tail = w.tail(12).copy()
        tail["Alert level"] = ch["level"].reindex(tail.index).to_numpy()
        table = pd.DataFrame({
            "Week starting": tail.index.strftime("%Y-%m-%d"),
            "Cases": tail["cases"].astype(int).to_numpy(),
            "Hospitalized": tail["hospitalized"].astype(int).to_numpy(),
            "Deaths": tail["deaths"].astype(int).to_numpy(),
            "Rainfall (mm)": tail["rainfall_mm"].round(1).to_numpy(),
            "Alert level": tail["Alert level"].to_numpy(),
        })
        lines = head + [f"Total cases in period: {int(w['cases'].sum())}",
                        f"Hospitalized: {int(w['hospitalized'].sum())}   Deaths: {int(w['deaths'].sum())}",
                        "Table: last 12 weeks."]
    elif report_type == "Forecast and alert report":
        levels = expected_levels(m_full, fc.index, fc["forecast"].to_numpy(), thr)
        table = pd.DataFrame({
            "Week starting": fc.index.strftime("%Y-%m-%d"),
            "Expected cases": fc["forecast"].round(1).to_numpy(),
            "Lower (95%)": fc["lower"].round(1).to_numpy(),
            "Upper (95%)": fc["upper"].round(1).to_numpy(),
            "Expected level": levels,
        })
        lines = head + [f"Model: {model_used}", f"Rainfall-to-cases lag: about {lag} week(s)",
                        f"Expected cases, next {len(fc)} weeks: {fc['forecast'].sum():.0f}"]
    else:
        table = barangay_priority(df_all)
        lines = head + ["Priority = 60% recent case rate (last 4 weeks) + 40% years with repeated surges.",
                        "Barangays at the top should get vector control first."]
    return {"title": f"Dengue Early Warning - {report_type}", "lines": lines,
            "table": table, "disclaimer": note}


def to_excel_bytes(rep) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"Report": [rep["title"]] + rep["lines"] + [rep["disclaimer"]]}).to_excel(
            xw, sheet_name="Summary", index=False)
        rep["table"].to_excel(xw, sheet_name="Table", index=False)
    return buf.getvalue()


def to_pdf_bytes(rep) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    def fmt(v):
        return f"{v:.2f}".rstrip("0").rstrip(".") if isinstance(v, (float, np.floating)) else str(v)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    ss = getSampleStyleSheet()
    story = [Paragraph(escape(rep["title"]), ss["Title"])]
    for ln in rep["lines"]:
        story.append(Paragraph(escape(ln), ss["BodyText"]))
    story.append(Spacer(1, 10))
    tbl = rep["table"].head(40)
    data = [[str(c) for c in tbl.columns]] + [[fmt(v) for v in row] for row in tbl.itertuples(index=False)]
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f8")]),
    ]))
    story += [t, Spacer(1, 12), Paragraph(escape(rep["disclaimer"]), ss["Italic"])]
    doc.build(story)
    return buf.getvalue()
