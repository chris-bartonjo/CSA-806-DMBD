"""Small working model of the three-zone public health data lake (CSA 806 Module 4).

All data is simulated. 47 counties, 90 days.
  raw/       files as they arrive (admissions CSV per county per day, vaccination JSON, sensor JSON lines),
             including duplicate rows, a bad date and missing values on purpose
  cleansed/  Parquet partitioned by source, validated, deduplicated, patient IDs replaced by keyed hashes
  curated/   daily county counts, vaccination coverage, daily water summary, outbreak alerts
A cholera-like event is planted in one county. Free chlorine at its clinics drops on day 60 and acute
watery diarrhoea (AWD) admissions rise from day 62. The outbreak query (EARS C2 style) is run on the
curated zone with DuckDB and checked against the water feed.
"""
import hashlib
import json
import shutil
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
LAKE = HERE / "lake"
RAW, CLEAN, CUR = LAKE / "raw", LAKE / "cleansed", LAKE / "curated"
SECRET = b"demo-key-kept-in-a-vault"  # in production the key lives in a key vault, never in code
rng = np.random.default_rng(806)

COUNTIES = ["Mombasa", "Kwale", "Kilifi", "Tana River", "Lamu", "Taita Taveta", "Garissa", "Wajir", "Mandera",
            "Marsabit", "Isiolo", "Meru", "Tharaka Nithi", "Embu", "Kitui", "Machakos", "Makueni", "Nyandarua",
            "Nyeri", "Kirinyaga", "Murang'a", "Kiambu", "Turkana", "West Pokot", "Samburu", "Trans Nzoia",
            "Uasin Gishu", "Elgeyo Marakwet", "Nandi", "Baringo", "Laikipia", "Nakuru", "Narok", "Kajiado",
            "Kericho", "Bomet", "Kakamega", "Vihiga", "Bungoma", "Busia", "Siaya", "Kisumu", "Homa Bay",
            "Migori", "Kisii", "Nyamira", "Nairobi"]
DAYS = pd.date_range("2026-08-01", periods=90, freq="D")
HOT, START = "Kisumu", 60  # planted event: chlorine drops on day 60, AWD rises from day 62
DIAG = {"AWD": 3.0, "Malaria": 9.0, "Pneumonia": 5.0, "Measles": 0.3, "Other": 25.0}


def simulate_raw():
    if LAKE.exists():
        shutil.rmtree(LAKE)
    stats = {"admission_rows": 0, "vaccination_rows": 0, "sensor_rows": 0}
    for ci, county in enumerate(COUNTIES, start=1):
        scale = rng.uniform(0.6, 1.6)
        for di, day in enumerate(DAYS):
            rows = []
            for dx, lam in DIAG.items():
                mu = lam * scale
                if county == HOT and dx == "AWD" and di >= START + 2:
                    mu *= 1 + 1.2 * min(di - START - 1, 6)  # grows for a week then holds
                for _ in range(rng.poisson(mu)):
                    rows.append({"facility_id": f"F{ci:02d}{rng.integers(1, 9)}", "county_code": ci,
                                 "admit_date": day.strftime("%Y-%m-%d"), "patient_id": f"P{rng.integers(1e7)}",
                                 "age": int(rng.integers(0, 90)), "sex": rng.choice(["F", "M"]), "diagnosis": dx})
            df = pd.DataFrame(rows)
            if len(df) and rng.random() < 0.05:  # resent file chunk gives duplicates
                df = pd.concat([df, df.head(3)])
            if len(df) and rng.random() < 0.02:
                df.loc[df.index[0], "admit_date"] = "2026-13-45"  # bad date from a clinic system
            out = RAW / "admissions" / f"date={day:%Y-%m-%d}" / f"county={ci:02d}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False)
            stats["admission_rows"] += len(df)

            vac = [{"county_code": ci, "date": f"{day:%Y-%m-%d}", "antigen": a,
                    "doses": int(rng.poisson(40 * scale if a != "MCV1" else 12 * scale))}
                   for a in ["OPV", "Penta", "MCV1"]]
            out = RAW / "vaccinations" / f"date={day:%Y-%m-%d}" / f"county={ci:02d}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(vac))
            stats["vaccination_rows"] += len(vac)

            lines = []
            for s in range(3):  # 3 clinic sensors per county, every 2 hours in the demo (15 min in the design)
                for h in range(0, 24, 2):
                    cl = rng.normal(0.6, 0.12)
                    tb = abs(rng.normal(1.5, 0.6))
                    if county == HOT and di >= START:
                        cl, tb = rng.normal(0.12, 0.05), abs(rng.normal(7, 2))
                    lines.append(json.dumps({"sensor_id": f"S{ci:02d}{s}", "county_code": ci,
                                             "ts": f"{day:%Y-%m-%d}T{h:02d}:00:00",
                                             "chlorine_mg_l": round(float(cl), 2) if rng.random() > 0.01 else None,
                                             "turbidity_ntu": round(float(tb), 2)}))
            out = RAW / "sensors" / f"date={day:%Y-%m-%d}" / f"county={ci:02d}.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("\n".join(lines))
            stats["sensor_rows"] += len(lines)
    return stats


def token(pid):
    return hashlib.sha256(SECRET + pid.encode()).hexdigest()[:16]


def build_zones(con):
    for p in (CLEAN, CUR):
        p.mkdir(parents=True, exist_ok=True)
    con.create_function("token", token, ["VARCHAR"], "VARCHAR")
    con.execute("CREATE TABLE county AS SELECT * FROM (VALUES " +
                ",".join(f"({i}, '{c.replace(chr(39), chr(39) * 2)}')" for i, c in enumerate(COUNTIES, 1)) +
                ") t(county_code, county_name)")
    # Cleansed zone. Validate dates, drop duplicates, pseudonymise, keep only needed fields (data minimisation).
    con.execute(f"""
        CREATE TABLE adm_clean AS
        SELECT DISTINCT facility_id, CAST(county_code AS INTEGER) AS county_code, TRY_CAST(admit_date AS DATE) AS admit_date,
               token(patient_id) AS patient_token,
               CASE WHEN CAST(age AS INTEGER) < 5 THEN '0-4' WHEN CAST(age AS INTEGER) < 15 THEN '5-14' WHEN CAST(age AS INTEGER) < 60 THEN '15-59' ELSE '60+' END AS age_band,
               sex, diagnosis
        FROM read_csv_auto('{RAW}/admissions/*/*.csv', union_by_name=true, all_varchar=true)
        WHERE TRY_CAST(admit_date AS DATE) IS NOT NULL""")
    con.execute(f"""
        CREATE TABLE sensor_clean AS
        SELECT DISTINCT sensor_id, county_code, CAST(ts AS TIMESTAMP) AS ts, chlorine_mg_l, turbidity_ntu
        FROM read_json_auto('{RAW}/sensors/*/*.jsonl', format='newline_delimited')""")
    con.execute(f"""
        CREATE TABLE vac_clean AS
        SELECT county_code, CAST(date AS DATE) AS date, antigen, doses
        FROM read_json_auto('{RAW}/vaccinations/*/*.json')""")
    for t in ("adm_clean", "sensor_clean", "vac_clean"):
        con.execute(f"COPY {t} TO '{CLEAN}/{t}.parquet' (FORMAT PARQUET)")

    # Curated zone. Aggregates only, no patient tokens.
    con.execute("""
        CREATE TABLE daily_admissions AS
        SELECT county_code, admit_date AS day, diagnosis, COUNT(*) AS cases
        FROM adm_clean GROUP BY ALL""")
    con.execute("""
        CREATE TABLE water_daily AS
        SELECT county_code, CAST(ts AS DATE) AS day,
               MIN(chlorine_mg_l) AS min_chlorine, MAX(turbidity_ntu) AS max_turbidity,
               COUNT(*) FILTER (WHERE chlorine_mg_l < 0.2 OR turbidity_ntu > 5) AS breaches
        FROM sensor_clean GROUP BY ALL""")
    con.execute("""
        CREATE TABLE vac_weekly AS
        SELECT county_code, date_trunc('week', date) AS week, antigen, SUM(doses) AS doses
        FROM vac_clean GROUP BY ALL""")
    for t in ("daily_admissions", "water_daily", "vac_weekly"):
        con.execute(f"COPY {t} TO '{CUR}/{t}.parquet' (FORMAT PARQUET)")


C2_SQL = """
WITH d AS (
  SELECT county_code, day, SUM(cases) AS cases
  FROM daily_admissions WHERE diagnosis = 'AWD' GROUP BY ALL
), b AS (
  SELECT county_code, day, cases,
         AVG(cases) OVER w AS base_mean,
         STDDEV_SAMP(cases) OVER w AS base_sd
  FROM d
  WINDOW w AS (PARTITION BY county_code ORDER BY day
               ROWS BETWEEN 9 PRECEDING AND 3 PRECEDING)
)
SELECT county_code, day, cases, base_mean, base_sd
FROM b
WHERE cases >= 5 AND cases > base_mean + 3 * GREATEST(base_sd, SQRT(base_mean), 1)
"""

LINKED_SQL = f"""
SELECT a.county_code, a.day, a.cases, ROUND(a.base_mean, 1) AS base_mean,
       MIN(w.min_chlorine) AS min_chlorine_3d
FROM ({C2_SQL}) a
JOIN water_daily w
  ON w.county_code = a.county_code
 AND w.day BETWEEN a.day - INTERVAL 3 DAY AND a.day
WHERE w.breaches >= 3
GROUP BY ALL
ORDER BY a.day
"""


def main():
    stats = simulate_raw()
    con = duckdb.connect()
    build_zones(con)
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("adm_clean", "sensor_clean", "vac_clean", "daily_admissions", "water_daily", "vac_weekly")}
    dropped = stats["admission_rows"] - counts["adm_clean"]
    c2 = con.execute(C2_SQL + " ORDER BY day").df()
    linked = con.execute(LINKED_SQL).df()
    hot = COUNTIES.index(HOT) + 1
    first_c2 = c2[(c2.county_code == hot) & (c2.day >= DAYS[START])].day.min()
    early_c2_hot = int(((c2.county_code == hot) & (c2.day < DAYS[START])).sum())
    other_c2 = int((c2.county_code != hot).sum())
    water_alert = con.execute(f"SELECT MIN(day) FROM water_daily WHERE county_code={hot} AND breaches >= 3").fetchone()[0]
    water_other = con.execute(f"SELECT COUNT(*) FROM water_daily WHERE county_code<>{hot} AND breaches >= 3").fetchone()[0]
    single_breach_days = con.execute("SELECT COUNT(*) FROM water_daily WHERE breaches BETWEEN 1 AND 2").fetchone()[0]
    raw_mb = sum(f.stat().st_size for f in RAW.rglob("*") if f.is_file()) / 1e6
    clean_mb = sum(f.stat().st_size for f in CLEAN.rglob("*") if f.is_file()) / 1e6

    summary = {
        "raw_rows": stats, "raw_mb": round(raw_mb, 1), "cleansed_mb": round(clean_mb, 1),
        "rows": counts, "admission_rows_dropped": int(dropped),
        "event_county": HOT, "chlorine_drop_day": str(DAYS[START].date()),
        "first_water_breach": str(water_alert), "first_c2_alert_event_county": str(pd.Timestamp(first_c2).date()),
        "c2_alerts_total": int(len(c2)), "c2_alerts_other_counties": other_c2, "c2_alerts_event_county_before_event": early_c2_hot,
        "water_alert_days_other_counties": int(water_other), "days_with_1_or_2_stray_breaches": int(single_breach_days),
        "linked_alerts_total": int(len(linked)),
        "linked_alerts_counties": sorted({COUNTIES[c - 1] for c in linked.county_code}),
        "first_linked_alert": str(pd.Timestamp(linked.day.min()).date()) if len(linked) else None,
    }
    (HERE / "results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # Figure. AWD cases and minimum chlorine for the event county.
    s = con.execute(f"""
        SELECT d.day, d.cases, w.min_chlorine FROM
          (SELECT day, SUM(cases) cases FROM daily_admissions WHERE county_code={hot} AND diagnosis='AWD' GROUP BY day) d
        JOIN water_daily w ON w.county_code={hot} AND w.day = d.day ORDER BY d.day""").df()
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=200)
    ax.bar(s.day, s.cases, color="#4a7fb5", width=0.8, label="AWD admissions")
    ax.set_ylabel("AWD admissions per day")
    ax2 = ax.twinx()
    ax2.plot(s.day, s.min_chlorine, color="#d1495b", lw=1.6, label="Lowest free chlorine")
    ax2.axhline(0.2, color="#d1495b", ls=":", lw=1)
    ax2.set_ylabel("Free chlorine mg/L")
    ax2.set_ylim(0, 1)
    ax.axvline(first_c2, color="black", ls="--", lw=1)
    ax.text(first_c2, ax.get_ylim()[1] * 0.92, "  C2 alert", fontsize=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, frameon=False)
    ax.set_title(f"Simulated event in {HOT}. Daily AWD admissions and clinic water chlorine", fontsize=9)
    for a in (ax, ax2):
        a.tick_params(labelsize=8)
        a.spines["top"].set_visible(False)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "outbreak_signal.png")
    (HERE / "c2_query.sql").write_text(C2_SQL.strip() + "\n")


if __name__ == "__main__":
    main()
