# Module 7: DBSCAN clustering of Kenyan health facilities

DBSCAN on the GPS positions of Kenya's public health centres and hospitals, in one notebook, `dbscan_facilities.ipynb`, with scikit-learn.

## Data

- **Facilities.** The geocoded list of public health facilities in sub-Saharan Africa from the KEMRI-Wellcome Trust Research Programme (Maina et al., 2019), on the [Humanitarian Data Exchange](https://data.humdata.org/dataset/health-facilities-in-sub-saharan-africa) under CC BY 4.0. It covers government, faith-based, NGO and local authority facilities, not private ones.
- **County boundaries.** The Kenya admin 1 boundaries from [HDX (cod-ab-ken)](https://data.humdata.org/dataset/cod-ab-ken), used to check each facility's county and to draw the maps.
- **Cleaning.** 6,146 Kenyan rows. 102 rows with no position, 3 duplicates and 22 rows outside their stated county were dropped, leaving 6,019.
- **Subset.** Only the 1,440 health centres (1,039) and hospitals (401) are clustered. With all 6,019 facilities, one cluster held 81% of the points.

## Method

- Distances are great-circle distances (`metric="haversine"` with `algorithm="ball_tree"`) on the positions in radians, so eps is set in kilometres.
- A k-distance plot for k = 4 to 12 gives a knee between about 19 and 30 km.
- A grid of eps 10 to 30 km and minPts 4 to 12 (25 runs) is scored by the number of clusters, the share of noise, the size of the largest cluster and the silhouette score.
- The chosen setting is **eps = 25 km and minPts = 12** (silhouette 0.431 on the clustered points).

## Results

| Cluster | Facilities | Main counties |
|---|---|---|
| 1 | 615 | Kakamega, Homa Bay, Nyamira, Kisii (western Kenya, 20 counties) |
| 2 | 455 | Nairobi, Kiambu, Meru, Nakuru (central Kenya, 17 counties) |
| 3 | 30 | Mombasa, Kilifi, Kwale |
| 4 | 16 | Taita Taveta |
| 5 | 12 | Kitui, Machakos |
| Noise | 312 (21.7%) | Mostly the arid north and east |

In Wajir, Garissa, Turkana, Mandera, Marsabit, Samburu, Tana River and Lamu every health centre and hospital is noise. The noise points show where facilities are far apart, which is where people travel furthest for care.

![Clusters and noise on the county map](figures/fig3_clusters_map.png)

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace dbscan_facilities.ipynb   # or open it in Jupyter
```

The notebook downloads both files from HDX into `data/` on the first run (about 9 MB, no login needed). It writes the figures to `figures/` and the numbers to `results_dbscan.json`. DBSCAN has no random part, so the results repeat exactly.

## Reference

Maina, J., Ouma, P. O., Macharia, P. M., Alegana, V. A., Mitto, B., Fall, I. S., Noor, A. M., Snow, R. W. and Okiro, E. A. (2019). A spatial database of health facilities managed by the public health sector in sub-Saharan Africa. *Scientific Data*, 6, 134.
