"""Write and run farmer_inputs_arm.ipynb (CSA 806 Module 8 mini-project 41714).

The notebook loads farm input distribution records from Kaggle, turns them into one basket per farmer
per season, mines frequent input combinations with Apriori and FP-Growth (mlxtend), builds association
rules and saves figures and results for the report.
Run:  python make_notebook.py
"""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
NB = HERE / "farmer_inputs_arm.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Farmer Input Purchase Analysis with Association Rule Mining

CSA 806 Data Mining and Big Data, Module 8, mini-project (41714).

**Task.** Use farmer input purchase records, preprocess them, run two association rule mining
algorithms to find inputs that farmers take together, and propose input bundles.

**Data.** *Agri Value-Chain: CSC_307_GRP_13_2026 (Synthetic)* on Kaggle
(`maalejoel/agri-value-chain-csc-307-grp-13-2026-synthetic`, CC BY 4.0). It is a data warehouse for
smallholder farmers in the Upper West Region of Ghana, 2021 to 2025, designed from the forms of the Wa
Municipal Department of Agriculture. The fact table `FactInputDistribution` copies the *Farm Inputs
Distribution Register*: one line per farmer, input and season, with the quantity issued and the input
programme. **The records are synthetic.** No real farmer is represented, so the results show the
method and the kind of advice it gives, not facts about real farmers. No open transaction-level
agro-dealer dataset from Kenya was found on Kaggle.

**Algorithms.** Apriori (level by level with candidate generation) and FP-Growth (FP-tree, no
candidates), both from `mlxtend`.
""")

code("""
import json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

warnings.filterwarnings("ignore", category=DeprecationWarning)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 70)
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
BLUE, GREY, RED = "#2a6f97", "#9aa5b1", "#c0392b"
""")

md("""
## 1. Load the data

`kagglehub` downloads the public dataset without a login. Four tables are needed: the distribution
register (fact table), and the farmer, input and programme dimensions.
""")

code("""
path = Path(kagglehub.dataset_download("maalejoel/agri-value-chain-csc-307-grp-13-2026-synthetic"))
dist = pd.read_csv(path / "fact_input_distribution.csv")
farmer = pd.read_csv(path / "dim_farmer.csv")
inp = pd.read_csv(path / "dim_input.csv")
prog = pd.read_csv(path / "dim_programme.csv")
season = pd.read_csv(path / "dim_season.csv")
print("distribution lines:", dist.shape, "| farmer versions:", len(farmer), "| inputs:", len(inp))
inp[["input_code", "input_type", "input_name", "pack_size"]]
""")

md("""
## 2. Preprocess

Steps:

1. **Quality checks.** Missing values, duplicate lines and quantities of zero or less are counted and removed.
2. **Join the dimensions.** `farmer_key` is a *Type 2 slowly changing dimension* key, so one farmer can
   have several keys over time. It is mapped back to the stable `farmer_id`, otherwise one farmer's
   season would be split into two baskets.
3. **Readable item names.** Each input gets a short name at two levels:
   - *product level* (for example NPK 15-15-15, Urea, Maize seed Obatanpa);
   - *input family level*, where products that do the same job are grouped (NPK basal fertiliser,
     nitrogen top-dress, herbicide, insecticide, and seed by crop).
4. **Baskets.** One basket = all inputs one farmer received in one season. Baskets with one item are
   kept, because they are real records and they count in the support denominator.
5. **One-hot table.** `TransactionEncoder` turns the baskets into a True/False table, one column per item.
""")

code("""
before = len(dist)
print("missing values:", int(dist.isna().sum().sum()), "| duplicate lines:", int(dist.duplicated().sum()),
      "| quantity <= 0:", int((dist.quantity_distributed <= 0).sum()))
dist = dist.dropna().drop_duplicates()
dist = dist[dist.quantity_distributed > 0]
print("lines kept:", len(dist), "of", before)

d = (dist.merge(farmer[["farmer_key", "farmer_id"]], on="farmer_key")
         .merge(inp[["input_key", "input_code", "input_type", "input_name"]], on="input_key")
         .merge(prog[["programme_key", "programme_name"]], on="programme_key")
         .merge(season[["season_key", "season_year", "district_code"]], on="season_key"))
print("farmers:", d.farmer_id.nunique(), "| SCD keys:", d.farmer_key.nunique(), "| seasons:",
      sorted(d.season_year.unique()))

PRODUCT = {"FRT-N15": "NPK 15-15-15", "FRT-N23": "NPK 23-10-5", "FRT-URE": "Urea",
           "FRT-SOA": "Ammonium sulphate", "AGC-GLY": "Glyphosate", "AGC-LCY": "Lambda-cyhalothrin"}
FAMILY = {"FRT-N15": "NPK basal", "FRT-N23": "NPK basal", "FRT-URE": "N top-dress",
          "FRT-SOA": "N top-dress", "AGC-GLY": "Herbicide", "AGC-LCY": "Insecticide"}
CROP = {"MAZ": "Maize", "MIL": "Millet", "SOR": "Sorghum", "GNU": "Groundnut", "SOY": "Soybean"}

def product(r):
    if r.input_code in PRODUCT:
        return PRODUCT[r.input_code]
    return CROP[r.input_code[4:7]] + " seed " + r.input_name.split(" - ")[1]

d["product"] = d.apply(product, axis=1)
d["family"] = d.input_code.map(lambda c: FAMILY.get(c) or CROP[c[4:7]] + " seed")
d[["farmer_id", "season_year", "input_code", "product", "family", "quantity_distributed", "programme_name"]].head()
""")

code("""
def baskets(col):
    return d.groupby(["farmer_id", "season_year"])[col].apply(lambda x: sorted(set(x)))

def onehot(b):
    te = TransactionEncoder()
    return pd.DataFrame(te.fit(b.tolist()).transform(b.tolist()), columns=te.columns_)

b_prod, b_fam = baskets("product"), baskets("family")
X_prod, X_fam = onehot(b_prod), onehot(b_fam)
sizes = b_prod.str.len()
print("baskets (farmer x season):", len(b_prod))
print("items per basket:", sizes.value_counts().sort_index().to_dict(), "| mean", round(sizes.mean(), 2))
print("one-hot tables:", X_prod.shape, X_fam.shape)
b_prod.head()
""")

md("""
## 3. Explore the baskets

How often each input appears (its support) and how many inputs a farmer takes in one season.
""")

code("""
sup_fam = X_fam.mean().sort_values()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
ax[0].barh(sup_fam.index, sup_fam.values, color=BLUE, height=0.6)
for y, v in enumerate(sup_fam.values):
    ax[0].text(v + 0.004, y, f"{v:.2f}", va="center", fontsize=8)
ax[0].set_xlabel("Support (share of baskets)"); ax[0].set_title("How often each input family is taken")
vc = sizes.value_counts().sort_index()
ax[1].bar(vc.index.astype(str), vc.values, color=BLUE, width=0.6)
ax[1].set_xlabel("Inputs in the basket"); ax[1].set_ylabel("Baskets"); ax[1].set_title("Basket size")
plt.tight_layout(); plt.savefig(FIG / "fig1_items_baskets.png", dpi=150); plt.show()
sup_fam.sort_values(ascending=False).round(3)
""")

md("""
## 4. Algorithm 1: Apriori

Apriori counts single items, keeps those above the minimum support, joins them into pairs, prunes any
candidate with an infrequent subset (the Apriori property) and repeats. A minimum support of **0.01**
(an input combination taken by at least 1% of farmer seasons, about 34 baskets) is used because many
useful bundles, such as a seed with its fertiliser, are taken by only a few percent of farmers.
""")

code("""
MIN_SUP = 0.01
t = time.perf_counter(); fi_ap = apriori(X_fam, min_support=MIN_SUP, use_colnames=True); t_ap = time.perf_counter() - t
fi_ap["size"] = fi_ap.itemsets.str.len()
print(f"Apriori: {len(fi_ap)} frequent itemsets in {t_ap*1000:.1f} ms | by size:",
      fi_ap["size"].value_counts().sort_index().to_dict())
fi_ap[fi_ap["size"] > 1].sort_values("support", ascending=False).head(10)
""")

md("""
## 5. Algorithm 2: FP-Growth

FP-Growth reads the baskets twice, builds an FP-tree in which baskets with the same leading inputs
share a branch, and grows patterns from each item's conditional tree. No candidate sets are made.
The same minimum support is used, so both algorithms must return the same itemsets.
""")

code("""
t = time.perf_counter(); fi_fp = fpgrowth(X_fam, min_support=MIN_SUP, use_colnames=True); t_fp = time.perf_counter() - t
key = lambda df: dict(zip(df.itemsets, df.support.round(10)))
same = key(fi_ap) == key(fi_fp)
print(f"FP-Growth: {len(fi_fp)} frequent itemsets in {t_fp*1000:.1f} ms | same itemsets and supports as Apriori: {same}")
""")

md("""
**Timing.** On 3,437 small baskets both run in milliseconds. To see how they scale, the baskets are
copied 10 to 100 times (supports stay the same, only the amount of data grows) and both algorithms are
timed at three support levels. Times are the best of three runs and vary a little between machines.
""")

code("""
def best(fn, X, s, n=3):
    out = []
    for _ in range(n):
        t = time.perf_counter(); fn(X, min_support=s, use_colnames=True); out.append(time.perf_counter() - t)
    return min(out)

timing = []
for mult in (1, 10, 50, 100):
    Xm = pd.concat([X_fam] * mult, ignore_index=True)
    for s in (0.05, 0.01, 0.005):
        timing.append(dict(rows=len(Xm), min_support=s, apriori_s=best(apriori, Xm, s), fpgrowth_s=best(fpgrowth, Xm, s)))
timing = pd.DataFrame(timing)
timing.round(4)
""")

code("""
fig, ax = plt.subplots(figsize=(6.4, 3.6))
sub = timing[timing.min_support == 0.005]
ax.plot(sub.rows, sub.apriori_s, "o-", color=RED, lw=2, ms=6, label="Apriori")
ax.plot(sub.rows, sub.fpgrowth_s, "s-", color=BLUE, lw=2, ms=6, label="FP-Growth")
ax.set_xlabel("Baskets"); ax.set_ylabel("Seconds (best of 3)")
ax.set_title("Run time as the data grows (min support 0.005)"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(FIG / "fig2_timing.png", dpi=150); plt.show()
""")

md("""
## 6. Association rules

Rules are built from the frequent itemsets with `association_rules`. A rule is kept when its
**confidence is at least 0.40** and its **lift is above 1.2**. The lift filter matters here. Herbicide
is in 32% of baskets, so rules ending in herbicide can show fair confidence just because herbicide is
popular. Lift removes that effect.
""")

code("""
rules = association_rules(fi_fp, metric="confidence", min_threshold=0.0)
rules["rule"] = rules.antecedents.map(lambda s: " + ".join(sorted(s))) + "  →  " + rules.consequents.map(lambda s: " + ".join(sorted(s)))
strong = rules[(rules.confidence >= 0.40) & (rules.lift > 1.2)].sort_values(["lift", "support"], ascending=False)
print("all rules:", len(rules), "| strong rules:", len(strong))
strong[["rule", "support", "confidence", "lift"]].round(3).head(15)
""")

code("""
fig, ax = plt.subplots(figsize=(6.6, 4))
sc = ax.scatter(rules.support, rules.confidence, c=rules.lift, cmap="Blues", vmin=0, vmax=4,
                s=36, edgecolor="#33475b", linewidth=0.4)
ax.axhline(0.40, color=GREY, ls="--", lw=1); ax.text(0.09, 0.42, "confidence 0.40", color="#555", fontsize=8)
cb = plt.colorbar(sc); cb.set_label("Lift")
ax.set_xlabel("Support"); ax.set_ylabel("Confidence"); ax.set_title("All rules at input family level")
plt.tight_layout(); plt.savefig(FIG / "fig3_rules_scatter.png", dpi=150); plt.show()
""")

md("""
### 6.1 Product level: which fertilisers go together

The same steps at product level show which NPK grade is paired with which top-dress product.
""")

code("""
fi_p = fpgrowth(X_prod, min_support=MIN_SUP, use_colnames=True)
fi_p_ap = apriori(X_prod, min_support=MIN_SUP, use_colnames=True)
print("product level itemsets, FP-Growth:", len(fi_p), "| Apriori:", len(fi_p_ap),
      "| same:", key(fi_p) == key(fi_p_ap))
r_p = association_rules(fi_p, metric="confidence", min_threshold=0.0)
r_p["rule"] = r_p.antecedents.map(lambda s: " + ".join(sorted(s))) + "  →  " + r_p.consequents.map(lambda s: " + ".join(sorted(s)))
strong_p = r_p[(r_p.confidence >= 0.30) & (r_p.lift > 1.2)].sort_values("lift", ascending=False)
strong_p[["rule", "support", "confidence", "lift"]].round(3)
""")

md("""
### 6.2 Inputs that do *not* go together

Rules with lift well below 1 show inputs that farmers seldom take together. These should not be bundled.
""")

code("""
pairs = rules[(rules.antecedents.str.len() == 1) & (rules.consequents.str.len() == 1)].copy()
pairs["pair"] = pairs.apply(lambda r: tuple(sorted(r.antecedents | r.consequents)), axis=1)
weak = pairs[pairs.lift < 0.8].sort_values("lift").drop_duplicates("pair")
single = pairs.set_index("rule")[["support", "confidence", "lift"]].round(3)
print("seed or herbicide with NPK (lift below 1 means no pull towards fertiliser):")
print(single.loc[[r for r in single.index if r.endswith("→  NPK basal") and ("seed" in r or "Herbicide" in r)]])
weak[["rule", "support", "confidence", "lift"]].round(3)
""")

md("""
### 6.3 Lift for every pair of input families

The heatmap shows the lift of each pair. Red cells (above 1) are inputs taken together more than chance.
Blue cells (below 1) are inputs that seldom go together.
""")

code("""
from matplotlib.colors import TwoSlopeNorm
order = sup_fam.sort_values(ascending=False).index.tolist()
L = pd.DataFrame(np.nan, index=order, columns=order)
for a in order:
    for b in order:
        if a != b:
            both = (X_fam[a] & X_fam[b]).mean()
            L.loc[a, b] = both / (X_fam[a].mean() * X_fam[b].mean())
fig, ax = plt.subplots(figsize=(7.4, 5.6))
im = ax.imshow(L.values, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=0.3, vcenter=1.0, vmax=4.0))
ax.set_xticks(range(len(order)), order, rotation=40, ha="right"); ax.set_yticks(range(len(order)), order)
ax.grid(False)
for i in range(len(order)):
    for j in range(len(order)):
        v = L.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if (v > 2.5 or v < 0.45) else "#222")
cb = plt.colorbar(im, fraction=0.04); cb.set_label("Lift (1 = no link)")
ax.set_title("Lift between input families")
plt.tight_layout(); plt.savefig(FIG / "fig4_pair_lift.png", dpi=150); plt.show()
L.round(2)
""")

md("""
## 7. Quantities for the bundles

A bundle also needs a pack size. The median quantity per acre for farmers who took both NPK and
top-dress is used to size the cereal fertiliser pack.
""")

code("""
both = b_fam[b_fam.map(lambda s: "NPK basal" in s and "N top-dress" in s)].index
q = d.set_index(["farmer_id", "season_year"]).loc[both].reset_index()
per_acre = q.groupby("family").quantity_per_acre.median().round(1)
print("farmer seasons with NPK and top-dress:", len(both))
per_acre[["NPK basal", "N top-dress"]]
""")

code("""
def pack(r):
    return {"rule": r.rule, "support": round(r.support, 4), "confidence": round(r.confidence, 4), "lift": round(r.lift, 3)}

res = {"lines": int(len(dist)), "farmers": int(d.farmer_id.nunique()), "baskets": int(len(b_prod)),
       "mean_basket": round(float(sizes.mean()), 2), "basket_sizes": {int(k): int(v) for k, v in vc.items()},
       "support_family": sup_fam.sort_values(ascending=False).round(4).to_dict(),
       "min_support": MIN_SUP, "itemsets": int(len(fi_fp)), "same_itemsets": bool(same),
       "itemsets_product": int(len(fi_p)),
       "t_apriori_ms": round(t_ap * 1000, 2), "t_fpgrowth_ms": round(t_fp * 1000, 2),
       "timing": timing.round(4).to_dict("records"),
       "n_rules": int(len(rules)), "n_strong": int(len(strong)),
       "strong_family": [pack(r) for r in strong.itertuples()],
       "strong_product": [pack(r) for r in strong_p.itertuples()],
       "weak": [pack(r) for r in weak.itertuples()],
       "to_npk": single.loc[[r for r in single.index if r.endswith("→  NPK basal")]].reset_index().to_dict("records"),
       "per_acre": per_acre.to_dict()}
Path("results_farmer_inputs.json").write_text(json.dumps(res, indent=2))
print("saved results_farmer_inputs.json")
""")

md("""
## 8. Bundle recommendations

The rules lead to these bundles (details in the report):

1. **Cereal fertiliser pack.** NPK basal + nitrogen top-dress in a 2 to 1 ratio by weight, sold as one
   pack and issued in two splits. Every farmer who took top-dress also took NPK (confidence 1.0, lift 3.64).
2. **Top-dress offer at every NPK issue.** About 47% of NPK takers also take top-dress, so the other half
   is a ready market and a yield gain.
3. **Matched fertiliser grades.** NPK 15-15-15 with ammonium sulphate or urea, and NPK 23-10-5 with urea,
   stocked and ordered together.
4. **Kept separate.** Seed and crop protection have lift close to or below 1 with NPK (0.60 to 1.09), and groundnut
   and soybean seed have lift 0.58 with each other. These stay as single offers.

Rules such as *Herbicide + NPK basal → N top-dress* (lift 3.94) look strong, but herbicide alone has
lift 0.75 with NPK. Their strength comes from the NPK → top-dress link, not from herbicide.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
for c in nb.cells:
    if c.cell_type == "code":
        c.outputs = [o for o in c.outputs if not (o.get("output_type") == "stream" and o.get("name") == "stderr")]
nbf.write(nb, NB)
print("wrote", NB)
