"""
generate_data.py
Makes SYNTHETIC weekly dengue data for Talacogon (16 barangays x weekly records).
It is only a placeholder so the dashboard can run.
Replace dengue_talacogon.csv with the real aggregated data from the
Municipal Health Office (cases) and PAGASA (rainfall) when you have it.
Keep the same 28 column names and the dashboard will work the same way.

Run:  python generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
TOTAL_POP = 37744          # Talacogon, 2024 census (from the proposal)
# The 16 barangays of Talacogon, Agusan del Sur, with 2020 census population (PSA PSGC list)
BARANGAYS_2020 = {
    "Buena Gracia": 2187, "Causwagan": 3132, "Culi": 566, "Del Monte": 7777,
    "Desamparados": 1864, "Labnig": 3426, "Sabang Gibung": 833, "San Agustin": 4012,
    "San Isidro": 987, "San Nicolas": 2360, "Zamora": 1316, "Zillovia": 4856,
    "La Flora": 1397, "Maharlika": 961, "Marbon": 1844, "Batucan": 2160,
}
BARANGAY_NAMES = list(BARANGAYS_2020)
N_BRGY = len(BARANGAY_NAMES)
OUT = Path(__file__).parent / "dengue_talacogon.csv"


def build() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    weeks = pd.date_range("2021-01-04", "2026-11-23", freq="W-MON")
    T, B = len(weeks), N_BRGY
    doy = weeks.dayofyear.to_numpy()

    # ---------- weather (one station for the whole municipality) ----------
    base = 45 + 40 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    rain = rng.gamma(1.6, base / 1.6)
    storm = rng.random(T) < 0.04
    rain = np.round(rain + storm * rng.uniform(80, 180, T), 1)
    rainy_days = np.clip(np.round(1 + rain / 22 + rng.normal(0, 0.8, T)), 0, 7).astype(int)
    temp = np.round(27.5 + 1.3 * np.sin(2 * np.pi * (doy - 100) / 365.25) + rng.normal(0, 0.5, T), 1)
    hum = np.round(np.clip(78 + 0.05 * rain + rng.normal(0, 2.5, T), 65, 98), 1)

    # ---------- municipal weekly cases (driven by rain 3-4 weeks earlier) ----------
    rs = pd.Series(rain)
    drive = (0.5 * rs.shift(3).fillna(rs.mean()) + 0.5 * rs.shift(4).fillna(rs.mean())).to_numpy()
    bump = np.exp(-0.5 * ((doy - 230) / 28) ** 2)          # extra Jul-Sep season
    surge = np.ones(T)
    for start, end, mult in [("2022-07-25", "2022-09-26", 2.2),
                             ("2024-07-01", "2024-09-30", 2.6),
                             ("2026-07-27", "2026-10-12", 3.0)]:
        surge[(weeks >= start) & (weeks <= end)] = mult
    lam = (0.6 + 0.05 * drive) * (1 + 0.5 * bump) * surge
    n = 6
    total = rng.negative_binomial(n, n / (n + lam))

    # ---------- split cases over barangays ----------
    # population share from the real 2020 counts, scaled to the 2024 municipal total
    pop_w = np.array(list(BARANGAYS_2020.values()), dtype=float)
    pop_w = pop_w / pop_w.sum()
    pop = np.round(pop_w * TOTAL_POP).astype(int)
    hot = rng.lognormal(0, 0.45, B)
    for name in ("Del Monte", "Zillovia", "Labnig"):        # made-up repeat hotspots (synthetic)
        hot[BARANGAY_NAMES.index(name)] *= 1.8
    p = pop_w * hot
    p = p / p.sum()
    C = np.vstack([rng.multinomial(int(total[t]), p) for t in range(T)])   # (T, B)

    wk = np.repeat(np.arange(T), B)
    bi = np.tile(np.arange(B), T)
    N = T * B
    susp = C.ravel()
    prev = np.vstack([np.zeros((1, B), dtype=int), C[:-1]]).ravel()

    conf = rng.binomial(susp, 0.62)
    deaths = rng.binomial(conf, 0.008)
    hosp = rng.binomial(susp, 0.22)
    age = rng.multinomial(susp, [0.14, 0.33, 0.22, 0.27, 0.04])
    male = rng.binomial(susp, 0.52)

    cleanup = rng.poisson(0.08 + 0.10 * prev)
    fog = np.where((prev >= 2) & (rng.random(N) < 0.55), "Y", "N")
    info = rng.poisson(0.1 + 0.06 * prev)
    delay = np.clip(np.round(rng.normal(4, 1.5, N) + 0.25 * susp), 0, 21)

    pop_row = pop[bi]
    iso = weeks.isocalendar()
    rain_lag3 = rs.shift(3).fillna(rs.mean()).to_numpy()

    df = pd.DataFrame({
        "record_id": [f"TAL-{i + 1:05d}" for i in range(N)],
        "year": iso["year"].to_numpy()[wk],
        "month": weeks.month.to_numpy()[wk],
        "epi_week": iso["week"].to_numpy()[wk],
        "barangay": [BARANGAY_NAMES[b] for b in bi],
        "population": pop_row,
        "suspected_cases": susp,
        "confirmed_cases": conf,
        "deaths": deaths,
        "hospitalized": hosp,
        "age_0_4": age[:, 0],
        "age_5_14": age[:, 1],
        "age_15_24": age[:, 2],
        "age_25_59": age[:, 3],
        "age_60_plus": age[:, 4],
        "male_cases": male,
        "female_cases": susp - male,
        "rainfall_mm": rain[wk],
        "rainy_days": rainy_days[wk],
        "mean_temp_c": temp[wk],
        "humidity_pct": hum[wk],
        "cleanup_drives": cleanup,
        "fogging_done": fog,
        "info_sessions": info,
        "reporting_delay_days": delay,
        "case_rate_per_1000": np.round(susp / pop_row * 1000, 3),
        "cases_prev_week": prev,
        "rainfall_lag3_mm": rain_lag3[wk],
    })

    # a few missing values, like real records
    for col, share in [("humidity_pct", 0.025), ("mean_temp_c", 0.015), ("reporting_delay_days", 0.03)]:
        df.loc[rng.random(N) < share, col] = np.nan
    return df


if __name__ == "__main__":
    data = build()
    data.to_csv(OUT, index=False)
    print(f"Saved {OUT.name}: {data.shape[0]} rows x {data.shape[1]} columns")
