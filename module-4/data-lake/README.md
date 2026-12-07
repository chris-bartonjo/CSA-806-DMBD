# Module 4: Data Lake Design for a Kenyan Public Health Organization

A small working model of a three-zone data lake (raw, cleansed, curated) for a fictional public health body that collects hospital admissions, patient records, vaccinations and clinic water-quality sensor readings from Kenya's 47 counties. It runs the outbreak queries from the design on simulated data with DuckDB.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data_lake_demo.py        # about a minute; writes lake/, results.json and figures/outbreak_signal.png
```

## Design

![architecture](figures/architecture.png)

The diagram source is [`architecture.mmd`](architecture.mmd) (Mermaid, rendered with `mmdc -i architecture.mmd -o figures/architecture.png -b white -s 3 -w 1600`).

* **Hybrid hosting.** Raw and cleansed zones (identifiable data) sit on servers in Kenya (MinIO plus Spark). Only de-identified daily counts move to the cloud curated zone (S3, Spark, Trino, Superset and Grafana).
* **Ingestion.** NiFi for hourly and nightly batch loads (run by Airflow), Kafka for the 15-minute sensor stream.
* **Governance.** Atlas catalog and lineage, Ranger roles, KMS encryption and audit logs, in line with the Kenya Data Protection Act 2019.

## What the script does

All data is **simulated**: 47 counties, 90 days (1 Aug to 29 Oct 2026).

| Zone | In this model | Contents |
|---|---|---|
| raw | `lake/raw/` | admissions CSV per county per day, vaccination JSON, sensor JSON lines, with duplicate rows, bad dates and missing values on purpose |
| cleansed | `lake/cleansed/*.parquet` | validated, deduplicated, ages banded, patient IDs replaced by a keyed SHA-256 token |
| curated | `lake/curated/*.parquet` | daily admissions by county and diagnosis, weekly doses, daily water summary; no patient rows |

A cholera-like event is planted in Kisumu: free chlorine at its clinics falls on 30 September and acute watery diarrhea (AWD) admissions rise from 2 October.

Two detection rules are run:

* **Water rule (near real time):** free chlorine below 0.2 mg/L (WHO) or turbidity above 5 NTU in three or more readings in a day.
* **EARS C2 (daily batch)** on AWD admissions, in [`c2_query.sql`](c2_query.sql): today's count against the mean plus 3 SD of the 7 days ending 3 days earlier, with the SD floored at the square root of the mean.

## Results

![outbreak signal](figures/outbreak_signal.png)

From [`results.json`](results.json):

* 187,467 raw admission rows; 753 dropped as duplicates or bad dates. Raw zone 26.2 MB, cleansed Parquet 4.6 MB.
* The water rule fired on 30 September, the day chlorine fell, and in no other county.
* C2 flagged Kisumu on 2 October, the first day of the rise.
* C2 alone also raised 33 false alerts in other counties. Keeping only C2 alerts with a water breach in the same county in the previous three days left 6 alerts, all in Kisumu.

## Files

* `data_lake_demo.py` builds the three zones and runs both rules
* `c2_query.sql` the EARS C2 query on the curated table
* `architecture.mmd` diagram source
* `results.json` summary of the last run
* `figures/` architecture diagram and outbreak chart

## References

* Hutwagner, L. et al. (2003). The bioterrorism preparedness and response Early Aberration Reporting System (EARS). *Journal of Urban Health*, 80(Suppl 1), i89 to i96.
* Republic of Kenya (2019). The Data Protection Act, No. 24 of 2019.
* World Health Organization (2022). *Guidelines for drinking-water quality*, 4th edition incorporating the first and second addenda.
