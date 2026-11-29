# Module 5 mini-project: data reduction and OLAP

Three questions on data reduction and Online Analytical Processing (OLAP), one notebook each.

| Notebook | Question | Data |
|---|---|---|
| `q1_clinic_olap.ipynb` | Healthcare data analysis: dimensionality reduction, an OLAP cube, anonymisation of patient details | Simulated |
| `q2_microloan_reduction.ipynb` | Microloan data with 500 features: top-10 feature selection, PCA, effect on size, speed and accuracy | Simulated |
| `q3_store_warehouse.ipynb` | Data warehouse analysis: slice by product category, drill-down from months to days, roll-up to quarters | Kaggle, real |

## Q1. Clinic attendance, ailments and medicine supply (simulated)

110,079 clinic visits over 26 weeks (6 January to 6 July 2025) in 14 made-up clinics across the seven sub-counties of Kisumu County, with weekly stock records for 10 medicines. Names and ID numbers are random (IDs start with `SIM`). The seasonal patterns are built into the simulation, so the results show what the method finds, not facts about Kisumu.

- **Reduction:** identifiers dropped, visits summed to clinic-weeks (46.1 MB to 0.18 MB), 15 ailments grouped into 5, then PCA on the weekly ailment mix. Parallel analysis keeps 2 components: a rainy-season axis (malaria, diarrhoea) and a cold-season axis (URTI, pneumonia, asthma).
- **OLAP:** a pandas cube with the same output as `GROUP BY CUBE` (roll-up, slice, dice, drill-down, pivot). Malaria follows rain by about 4 weeks (r = 0.95). The monthly ordering rule leaves clinics without AL in late May, and amoxicillin starts to run out in late June.
- **Anonymisation:** HMAC-SHA256 pseudonyms with a key kept apart from the data, age bands, sub-county and week instead of exact values, then a k-anonymity check (k = 5). Records that were unique fell from 99.1% to 0%.

![Rain, ailments and medicine stock](figures/q1_trends.png)

## Q2. Microloan transaction data (simulated)

2,000,000 borrowers with 500 features (40 monthly measures over 12 months plus 20 profile fields, 4 GB as float32), generated from a few hidden factors. The default rate is 12.9%. A logistic regression is trained on each version of the data:

| Version | Size | Training time | Test AUC |
|---|---|---|---|
| All 500 features | 4,000 MB | about 5 s | 0.797 |
| Top 10 by correlation | 80 MB | about 0.25 s | 0.763 |
| 10 distinct measures | 80 MB | about 0.2 s | 0.771 |
| PCA of all 500 to 10 | 80 MB | about 0.5 s | 0.682 |
| Top 10, then PCA to 3 | 24 MB | about 0.2 s | 0.763 |

Unsupervised PCA on all features loses the default signal. Selecting first and then compressing keeps almost all of it at 0.6% of the size. Timings vary a little from run to run.

## Q3. Store sales data warehouse (Kaggle)

The Corporación Favorita data from the Kaggle competition *Store Sales - Time Series Forecasting* ([copy used](https://www.kaggle.com/datasets/isasof/dataset1-store-sales)): 3,000,888 rows of daily units sold for 33 product families in 54 stores in Ecuador, January 2013 to August 2017. It is loaded into a PostgreSQL star schema (`sql/`) with a staging, transform and load step. The warehouse totals match the CSV exactly.

![Star schema](figures/q3_star_schema.png)

- **Slice** on SCHOOL AND OFFICE SUPPLIES: Coast stores peak in April and May, Highland stores in August and September, which matches Ecuador's two school calendars.
- **Drill-down** for store 44 (Quito): April 2016 looks strong in the monthly view only because of the days after the 16 April earthquake.
- **Roll-up** with `GROUP BY ROLLUP`: quarters before July 2015 are affected by families that were not recorded and by store openings. A like-for-like roll-up (50 stores, from 2015 Q3) shows Q4 as the best quarter and year-on-year growth of 5% to 12%.

## Running it

```bash
docker compose up -d                      # PostgreSQL 17 on port 5433 (local test credentials), needed for Q3 only
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute q1_clinic_olap.ipynb q2_microloan_reduction.ipynb q3_store_warehouse.ipynb
```

- Q2 needs about 8 GB of free memory for the 4 GB data array.
- Q3 downloads about 21 MB from Kaggle with `kagglehub` (no account needed) into a git-ignored `data/` folder, and the database takes under 1 GB.
- To use another PostgreSQL server, set `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD` and `PGDATABASE`.
- `figures/q3_star_schema.png` is rendered from `q3_star_schema.mmd` with the Mermaid CLI.
