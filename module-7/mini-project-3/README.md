# Module 7 Mini-Project 3: clustering with Apache Spark and Hadoop HDFS

Two tasks, each run with PySpark 4.3 (Spark ML) on a laptop. Java 17 or later is needed for Spark.

| Folder | Task | Methods |
|---|---|---|
| [soil-rainfall/](soil-rainfall/) | Group Kenyan regions by soil and rainfall and propose farming improvements | Spark ML K-Means and Bisecting K-Means |
| [microfinance/](microfinance/) | Group microfinance clients by behaviour, store the data in HDFS, show why feature selection matters | Hadoop HDFS (Docker) and Spark ML K-Means |

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Task 1: counties by soil and rainfall

**Data.** One row per county (47), built by [`get_data.py`](soil-rainfall/get_data.py):

* **Rainfall** 2015 to 2024 from the [Open-Meteo history API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5), at one point inside each county: mean annual rain, year-to-year variation (CV), and the shares falling in the long rains (March to May) and short rains (October to December).
* **Topsoil** 0 to 30 cm from [ISRIC SoilGrids 2.0](https://soilgrids.org) through its WCS map service (about 1 km grid), averaged over every cell inside each county: pH, organic carbon, nitrogen, CEC, clay and sand.
* **County boundaries** from the IEBC file on the [Humanitarian Data Exchange](https://data.humdata.org/dataset/cod-ab-ken).

```bash
cd soil-rainfall
python get_data.py                 # writes data/kenya_county_soil_rainfall.csv (a few minutes)
jupyter notebook soil_rainfall_spark.ipynb
```

**Method.** Rainy days (r = 0.95 with rain), nitrogen (r = 0.98 with organic carbon) and clay (r = -0.91 with sand) are dropped, leaving 8 features. Features are divided by their standard deviation but **not centred**: Spark's Bisecting K-Means starts each split by nudging the parent centre in proportion to its size, so a first centre at zero never splits. K-Means and Bisecting K-Means are run for k = 2 to 7.

**Result (k = 4).** Silhouette 0.444 (K-Means) and 0.432 (Bisecting); adjusted Rand index 0.64; 39 of 47 counties fall in the same zone under both.

| Zone (K-Means) | Counties | Rain (mm) | Soil pH | Main advice |
|---|---|---|---|---|
| Arid north | 6 | 362 | 7.7 | Pastoralism support, water pans, irrigation along the Tana and Daua |
| Semi-arid east and coast | 10 | 906 | 6.4 | Plan for the short rains, early-maturing pulses and sorghum, zai pits, manure |
| Rift Valley mid-rainfall | 11 | 773 | 6.7 | Most fertile soil; conservation agriculture and small-scale irrigation |
| Wet highlands | 20 | 1,390 | 5.7 | Acidic soil; liming, less acidifying fertiliser, terraces, intensify |

![zones](soil-rainfall/figures/fig2_maps.png)

## Task 2: microfinance clients with HDFS and Spark

**Data.** No public Kenyan MFI transaction file exists, so the Kaggle [Bank Customer Segmentation](https://www.kaggle.com/datasets/shivamb/bank-customer-segmentation) file (1,048,567 transactions, Aug to Oct 2016) is used as a stand-in. Amounts are changed to KES at 1.5 per rupee.

**One-node HDFS in Docker and loading the data**

```bash
# download the CSV (public, no login)
python -c "import kagglehub; print(kagglehub.dataset_download('shivamb/bank-customer-segmentation'))"

docker run -d --name hdfs-mp3 --hostname localhost \
  -p 9870:9870 -p 8020:8020 -p 9864:9864 -p 9866:9866 -p 9867:9867 \
  -e "CORE-SITE.XML_fs.defaultFS=hdfs://localhost:8020" \
  -e "HDFS-SITE.XML_dfs.replication=1" \
  -e "HDFS-SITE.XML_dfs.namenode.rpc-bind-host=0.0.0.0" \
  -e "HDFS-SITE.XML_dfs.datanode.hostname=localhost" \
  -e "HDFS-SITE.XML_dfs.namenode.name.dir=/tmp/hadoop/nn" \
  -e "HDFS-SITE.XML_dfs.datanode.data.dir=/tmp/hadoop/dn" \
  -e "HDFS-SITE.XML_dfs.permissions.enabled=false" \
  apache/hadoop:3.4.1 bash -c 'hdfs namenode -format -force -nonInteractive; (hdfs datanode &); hdfs namenode'

docker cp <path printed above>/bank_transactions.csv hdfs-mp3:/tmp/
docker exec hdfs-mp3 hdfs dfs -mkdir -p /mfi/raw
docker exec hdfs-mp3 hdfs dfs -D dfs.blocksize=16m -put /tmp/bank_transactions.csv /mfi/raw/
docker exec hdfs-mp3 hdfs fsck /mfi/raw/bank_transactions.csv -files -blocks   # 5 blocks
```

Then run [`microfinance/mfi_spark_clustering.ipynb`](microfinance/mfi_spark_clustering.ipynb). Spark reads `hdfs://localhost:8020/mfi/raw/bank_transactions.csv`, writes the client table to `/mfi/features/clients.parquet` and the segments to `/mfi/output/client_segments.parquet`. The NameNode web page is at http://localhost:9870.

**Feature selection.** 9 candidate client features are cut to 5. Total and largest amount repeat the average (r = 0.99 to 1.00), 85% of clients made one transaction, and gender is dropped for fairness. At k = 4 the silhouette is 0.22 with all 9 features and 0.36 with the 5 selected; unscaled data scores 0.52 but only splits by age and recency.

**Result.** K-Means (k = 4) on 838,045 clients, silhouette 0.357.

| Segment | Share | Median balance (KES) | Action for an MFI |
|---|---|---|---|
| Established older savers | 20% | 90,467 | Fixed deposits, larger loans, group guarantors |
| Active young savers | 38% | 22,923 | Mobile savings goals, first business loans |
| Dormant young savers | 36% | 20,162 | SMS or M-Pesa reminders, saving rewards |
| Near-zero balance spenders | 7% | 56 | Savings-first products before larger credit |

![feature selection](microfinance/figures/fig2_feature_selection.png)

## References

* Hersbach, H. et al. (2020). The ERA5 global reanalysis. *QJRMS*, 146(730), 1999-2049.
* Poggio, L. et al. (2021). SoilGrids 2.0. *SOIL*, 7(1), 217-240.
* Bansal, S. (2021). Bank customer segmentation (1M+ transactions). Kaggle.
