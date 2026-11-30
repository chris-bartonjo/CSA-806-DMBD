"""Build the county soil and rainfall table for Mini-Project 3 task 1.

One point is taken inside each of the 47 counties (IEBC boundaries from HDX).
Rainfall and temperature for 2015 to 2024 come from the Open-Meteo history API (ERA5).
Topsoil properties for 0 to 30 cm come from ISRIC SoilGrids 2.0 (WCS map service, about 2 km grid),
averaged over every grid cell inside each county.
Output is data/kenya_county_soil_rainfall.csv.
"""
import io, json, time, urllib.request, zipfile
from pathlib import Path
import numpy as np, pandas as pd
from matplotlib.path import Path as MPath
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"; DATA.mkdir(exist_ok=True)
GEO = DATA / "ken_admin1.geojson"
URL_GEO = ("https://data.humdata.org/dataset/e66dbc70-17fe-4230-b9d6-855d192fc05c/resource/"
           "674ea496-5451-4312-bcab-8aa95fa3f36c/download/ken_admin_boundaries.geojson.zip")

def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return r.read()
        except Exception as e:
            print("  retry", i + 1, e); time.sleep(20)
    raise RuntimeError(url)

# 1. One point inside each county
if not GEO.exists():
    zipfile.ZipFile(io.BytesIO(get(URL_GEO))).extract("ken_admin1.geojson", DATA)
gj = json.loads(GEO.read_text())
rows = []
for f in gj["features"]:
    g = f["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    ring = max((np.array(p[0]) for p in polys), key=lambda a: len(a))
    x, y = ring[:, 0], ring[:, 1]
    a = x[:-1] * y[1:] - x[1:] * y[:-1]
    cx = ((x[:-1] + x[1:]) * a).sum() / (3 * a.sum()); cy = ((y[:-1] + y[1:]) * a).sum() / (3 * a.sum())
    path = MPath(ring)
    if not path.contains_point((cx, cy)):          # centroid outside the shape: use the nearest inside grid point
        gx, gy = np.meshgrid(np.linspace(x.min(), x.max(), 60), np.linspace(y.min(), y.max(), 60))
        pts = np.c_[gx.ravel(), gy.ravel()]; inside = pts[path.contains_points(pts)]
        cx, cy = inside[np.argmin(((inside - [cx, cy]) ** 2).sum(1))]
    p = f["properties"]
    name = p.get("adm1_name") or p.get("ADM1_EN") or p.get("shapeName")
    rows.append({"county": name.title().replace("'A", "'a"), "lat": round(float(cy), 4), "lon": round(float(cx), 4)})
pts = pd.DataFrame(rows).sort_values("county").reset_index(drop=True)
print(len(pts), "county points")

# 2. Rainfall and temperature, 2015 to 2024
CLIM = DATA / "climate_2015_2024.csv"
clim = [] if not CLIM.exists() else None
for s in (range(0, len(pts), 8) if clim is not None else []):
    b = pts.iloc[s:s + 8]
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude=" + ",".join(map(str, b.lat)) +
           "&longitude=" + ",".join(map(str, b.lon)) +
           "&start_date=2015-01-01&end_date=2024-12-31&daily=precipitation_sum,temperature_2m_mean&timezone=Africa%2FNairobi")
    res = json.loads(get(url)); res = res if isinstance(res, list) else [res]
    for (_, r), j in zip(b.iterrows(), res):
        d = pd.DataFrame(j["daily"]); d["time"] = pd.to_datetime(d["time"])
        d["y"] = d.time.dt.year; d["m"] = d.time.dt.month
        yr = d.groupby("y").precipitation_sum.sum()
        clim.append({"county": r.county, "elevation_m": j["elevation"],
                     "rain_mm": yr.mean(), "rain_cv_pct": 100 * yr.std() / yr.mean(),
                     "rainy_days": (d.precipitation_sum >= 1).groupby(d.y).sum().mean(),
                     "long_rains_pct": 100 * d[d.m.isin([3, 4, 5])].precipitation_sum.sum() / d.precipitation_sum.sum(),
                     "short_rains_pct": 100 * d[d.m.isin([10, 11, 12])].precipitation_sum.sum() / d.precipitation_sum.sum(),
                     "temp_c": d.temperature_2m_mean.mean()})
    print("  climate", s + len(b)); time.sleep(3)
if clim is not None:
    pd.DataFrame(clim).to_csv(CLIM, index=False)
clim = pd.read_csv(CLIM)

# 3. Topsoil 0 to 30 cm from the SoilGrids WCS, averaged inside each county
BOX = (33.9, 42.0, -4.8, 5.1); NX, NY = 810, 990          # about 1 km cells
props = {"phh2o": ("soil_ph", 10), "soc": ("soc_g_kg", 10), "nitrogen": ("nitrogen_g_kg", 100),
         "cec": ("cec_cmol_kg", 10), "clay": ("clay_pct", 10), "sand": ("sand_pct", 10)}
depths = {"0-5cm": 5, "5-15cm": 10, "15-30cm": 15}
grids = {}
for prop, (col, factor) in props.items():
    acc = 0
    for dep, wt in depths.items():
        f = DATA / f"sg_{prop}_{dep}.tif"
        if not f.exists():
            url = (f"https://maps.isric.org/mapserv?map=/map/{prop}.map&SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage"
                   f"&COVERAGEID={prop}_{dep}_mean&FORMAT=GEOTIFF_INT16&SUBSET=X({BOX[0]},{BOX[1]})&SUBSET=Y({BOX[2]},{BOX[3]})"
                   "&SUBSETTINGCRS=http://www.opengis.net/def/crs/EPSG/0/4326&OUTPUTCRS=http://www.opengis.net/def/crs/EPSG/0/4326"
                   f"&SCALESIZE=X({NX}),Y({NY})")
            f.write_bytes(get(url)); time.sleep(1)
        acc = acc + np.array(Image.open(f)).astype(float) * wt
    grids[col] = acc / sum(depths.values()) / factor
    print("  soil grid", prop)
valid = np.array(Image.open(DATA / "sg_phh2o_0-5cm.tif")) > 0             # 0 = no data (water, outside)
lon = BOX[0] + (np.arange(NX) + 0.5) * (BOX[1] - BOX[0]) / NX
lat = BOX[3] - (np.arange(NY) + 0.5) * (BOX[3] - BOX[2]) / NY
LON, LAT = np.meshgrid(lon, lat); cells = np.c_[LON.ravel(), LAT.ravel()]
soil = []
for f in gj["features"]:
    g = f["geometry"]
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    inside = np.zeros(len(cells), bool)
    for p in polys:
        inside |= MPath(np.array(p[0])).contains_points(cells)
    m = inside & valid.ravel()
    row = {"county": f["properties"]["adm1_name"].title().replace("'A", "'a"), "soil_cells": int(m.sum())}
    for col, a in grids.items():
        row[col] = float(a.ravel()[m].mean())
    soil.append(row)
soil = pd.DataFrame(soil)

out = pts.merge(clim, on="county").merge(soil, on="county").round(3)
out.to_csv(DATA / "kenya_county_soil_rainfall.csv", index=False)
print(out.shape); print(out.describe().T.round(2))
