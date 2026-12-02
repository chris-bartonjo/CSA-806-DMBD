"""Write and run arm_performance.ipynb (CSA 806 Module 8 assignment 41715).

Apriori, FP-Growth and ECLAT are run on two Kaggle retail datasets (Groceries and UCI Online Retail). The
notebook checks that all three return the same itemsets, then compares execution time and peak memory over a
range of minimum support values, and saves figures and results for the report.
Run:  python make_notebook.py
"""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
NB = HERE / "arm_performance.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Apriori, FP-Growth and ECLAT on Retail Transactions: Time and Memory

CSA 806 Data Mining and Big Data, Module 8, assignment 41715.

**Task.** Use Apriori, FP-Growth and ECLAT to analyse retail transactions in Python and compare their
execution time and memory use.

**Data.** Two public retail datasets from Kaggle, downloaded with `kagglehub` (no login needed):

* **Groceries** (`heeraldedhia/groceries-dataset`). 38,765 lines of member, date and item from a grocery
  store. Short baskets and few items (sparse data).
* **Online Retail** (`carrie1/ecommerce-data`, the UCI Online Retail dataset). 541,909 invoice lines from a UK
  online gift retailer, December 2010 to December 2011. Long baskets and thousands of products (denser data).

**Implementations.**

* Apriori and FP-Growth from `mlxtend` 0.25. Apriori is run in its default mode and in `low_memory=True` mode.
* ECLAT is not in `mlxtend`, so it is written here in `eclat.py`. Each item keeps the set of transaction IDs
  that contain it, stored as one Python integer used as a bitset. Support is the number of set bits after an
  AND. Itemsets are grown depth first inside each prefix class.
""")

code("""
import json, time, tracemalloc, warnings, platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub, mlxtend
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from eclat import eclat

warnings.filterwarnings("ignore", category=DeprecationWarning)
pd.set_option("display.width", 160); pd.set_option("display.max_colwidth", 80)
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
COL = {"Apriori": "#c0392b", "Apriori (low memory)": "#e59866", "FP-Growth": "#2a6f97", "ECLAT": "#1e8449"}
MARK = {"Apriori": "o", "Apriori (low memory)": "D", "FP-Growth": "s", "ECLAT": "^"}
print("Python", platform.python_version(), "| mlxtend", mlxtend.__version__, "| pandas", pd.__version__,
      "| machine", platform.machine())
""")

md("""
## 1. Load and preprocess

**Groceries.** One basket is everything one member bought on one date. Repeated items in a basket are kept once.

**Online Retail.** One basket is one invoice. These rows are removed:

* cancelled invoices (number starting with C), and lines with quantity or price of zero or less;
* lines with no product description;
* lines whose stock code does not start with a digit. These are not products (POST and DOT postage, bank
  charges, Amazon fees, manual entries). Postage is on most foreign invoices and would create false rules.
""")

code("""
g = pd.read_csv(Path(kagglehub.dataset_download("heeraldedhia/groceries-dataset")) / "Groceries_dataset.csv")
groc = g.groupby(["Member_number", "Date"]).itemDescription.apply(lambda s: sorted(set(s))).tolist()

e = pd.read_csv(Path(kagglehub.dataset_download("carrie1/ecommerce-data")) / "data.csv", encoding="ISO-8859-1",
                dtype={"InvoiceNo": str, "StockCode": str})
n0 = len(e)
e = e.dropna(subset=["Description"])
e = e[~e.InvoiceNo.str.startswith("C") & (e.Quantity > 0) & (e.UnitPrice > 0)]
e = e[e.StockCode.str[0].str.isdigit()]
e["Description"] = e.Description.str.strip()
retail = e.groupby("InvoiceNo").Description.apply(lambda s: sorted(set(s))).tolist()
print(f"Online Retail lines kept: {len(e):,} of {n0:,}")

def describe(name, B):
    lens = np.array([len(b) for b in B]); items = {i for b in B for i in b}
    return dict(dataset=name, baskets=len(B), items=len(items), mean_items=round(lens.mean(), 2),
                median_items=int(np.median(lens)), max_items=int(lens.max()),
                density=round(lens.mean() / len(items), 4))

info = pd.DataFrame([describe("Groceries", groc), describe("Online Retail", retail)])
info
""")

md("""
**Density** is the mean basket length divided by the number of items. Online Retail baskets are about ten
times longer than grocery baskets. This matters because longer baskets give more frequent itemsets of larger
size at the same minimum support.

The one-hot table (one True/False column per item) is built once for each dataset. `mlxtend` needs it.
ECLAT works from the basket lists and builds its own vertical TID sets.
""")

code("""
def onehot(B):
    te = TransactionEncoder()
    return pd.DataFrame(te.fit(B).transform(B), columns=te.columns_)

X_groc, X_ret = onehot(groc), onehot(retail)
for name, X in (("Groceries", X_groc), ("Online Retail", X_ret)):
    print(f"{name}: one-hot table {X.shape}, {X.values.nbytes / 2**20:.1f} MB")
""")

md("""
## 2. The ECLAT implementation

The full code is in `eclat.py`:
""")

code("""
print(Path("eclat.py").read_text())
""")

md("""
## 3. Do the three algorithms agree?

Before timing, each algorithm is run once on both datasets. The sets of frequent itemsets and their supports
must be identical, otherwise the comparison would not be fair.
""")

ALGOS = '''
ALGOS = {
    "Apriori": lambda B, X, s: apriori(X, min_support=s, use_colnames=True),
    "Apriori (low memory)": lambda B, X, s: apriori(X, min_support=s, use_colnames=True, low_memory=True),
    "FP-Growth": lambda B, X, s: fpgrowth(X, min_support=s, use_colnames=True),
    "ECLAT": lambda B, X, s: eclat(B, s),
}

def as_dict(df):
    return {k: round(v, 9) for k, v in zip(df.itemsets, df.support)}

for name, B, X, s in (("Groceries", groc, X_groc, 0.002), ("Online Retail", retail, X_ret, 0.02)):
    outs = {a: as_dict(f(B, X, s)) for a, f in ALGOS.items()}
    ref = outs["Apriori"]
    print(f"{name} at min support {s}: {len(ref)} itemsets | identical in all four runs:",
          all(o == ref for o in outs.values()))
'''
code(ALGOS)

md("""
## 4. Benchmark

For each dataset and minimum support:

* **Time** is the best of three runs, with nothing else measured at the same time.
* **Memory** is the peak memory allocated during one separate run, measured with Python's `tracemalloc`.
  NumPy and pandas report their array memory to `tracemalloc`, so it covers both Python objects and arrays.
  The one-hot table that is passed to `mlxtend` is built before the run and is not counted. ECLAT's TID sets
  are built inside the run and are counted.

Default Apriori is not run on Online Retail below support 0.02. Its peak memory grows fast as support falls
(2.5 GB at 0.02) and lower values would not fit in the 16 GB of this laptop.
""")

code("""
def bench(fn, B, X, s, reps=3):
    times = []
    for _ in range(reps):
        t = time.perf_counter(); r = fn(B, X, s); times.append(time.perf_counter() - t)
    tracemalloc.start(); fn(B, X, s); peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    return min(times), peak / 2**20, len(r)

PLAN = {"Groceries": (groc, X_groc, [0.02, 0.01, 0.005, 0.002, 0.001]),
        "Online Retail": (retail, X_ret, [0.05, 0.04, 0.03, 0.025, 0.02, 0.015, 0.01])}
rows = []
for ds, (B, X, sups) in PLAN.items():
    for s in sups:
        for a, f in ALGOS.items():
            if ds == "Online Retail" and a == "Apriori" and s < 0.02:
                continue
            t, m, n = bench(f, B, X, s)
            rows.append(dict(dataset=ds, min_support=s, algorithm=a, itemsets=n, seconds=t, peak_mb=m))
        print(ds, s, "done", flush=True)
bm = pd.DataFrame(rows)
bm.pivot_table(index=["dataset", "min_support", "itemsets"], columns="algorithm", values="seconds").round(3)
""")

code("""
bm.pivot_table(index=["dataset", "min_support", "itemsets"], columns="algorithm", values="peak_mb").round(1)
""")

code("""
fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
for c, ds in enumerate(PLAN):
    sub = bm[bm.dataset == ds]
    for r, (col, lab) in enumerate((("seconds", "Run time (s, best of 3)"), ("peak_mb", "Peak memory (MB)"))):
        ax = axes[r, c]
        for a in ALGOS:
            d = sub[sub.algorithm == a].sort_values("min_support")
            ax.plot(d.min_support, d[col], marker=MARK[a], color=COL[a], lw=2, ms=6, label=a)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xticks(PLAN[ds][2], [f"{s:g}" for s in PLAN[ds][2]], fontsize=8)
        ax.set_xlabel("Minimum support (lower to the right)"); ax.set_ylabel(lab)
        ax.set_title(f"{ds}: {lab.split(' (')[0].lower()}")
axes[0, 0].legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "fig1_time_memory.png", dpi=150); plt.show()
""")

code("""
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for ds, mk in (("Groceries", "o"), ("Online Retail", "s")):
    d = bm[(bm.dataset == ds) & (bm.algorithm == "ECLAT")].sort_values("min_support")
    ax.plot(d.min_support, d.itemsets, marker=mk, lw=2, ms=6, label=ds, color="#2a6f97" if ds == "Online Retail" else "#9aa5b1")
ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
ax.xaxis.set_minor_locator(plt.NullLocator())
ticks = sorted({s for _, _, ss in PLAN.values() for s in ss}, reverse=True)
ax.set_xticks(ticks, [f"{s:g}" for s in ticks], fontsize=8)
ax.set_xlabel("Minimum support (lower to the right)"); ax.set_ylabel("Frequent itemsets")
ax.set_title("How many itemsets each support level gives"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(FIG / "fig2_itemsets.png", dpi=150); plt.show()
""")

md("""
## 5. Why Apriori's memory grows so fast

`mlxtend`'s default Apriori counts all candidates of one size at once. It builds a True/False block of
*baskets x candidates x itemset size*, so memory grows with the number of candidates. The low-memory mode
loops over candidates in small batches instead. The count of candidate pairs that the default mode has to hold
shows the effect.
""")

code("""
cand = []
for ds, (B, X, sups) in PLAN.items():
    for s in sups:
        f1 = int((X.mean() >= s).sum())
        cand.append(dict(dataset=ds, min_support=s, frequent_items=f1, candidate_pairs=f1 * (f1 - 1) // 2,
                         block_mb_pairs=round(len(X) * f1 * (f1 - 1) // 2 * 2 / 2**20, 1)))
cand = pd.DataFrame(cand)
cand
""")

md("""
## 6. A look at the rules

The point of the task is performance, but the itemsets are also checked for sense. The strongest Online
Retail rules at support 0.02 are matched sets of the same product line in different colours.
""")

code("""
fi = fpgrowth(X_ret, min_support=0.02, use_colnames=True)
rules = association_rules(fi, metric="lift", min_threshold=1.0)
rules["rule"] = rules.antecedents.map(lambda s: " + ".join(sorted(s))) + "  →  " + rules.consequents.map(lambda s: " + ".join(sorted(s)))
top_ret = rules[rules.confidence >= 0.6].sort_values("lift", ascending=False).head(8)
fi_g = fpgrowth(X_groc, min_support=0.002, use_colnames=True)
rules_g = association_rules(fi_g, metric="lift", min_threshold=1.0)
rules_g["rule"] = rules_g.antecedents.map(lambda s: " + ".join(sorted(s))) + "  →  " + rules_g.consequents.map(lambda s: " + ".join(sorted(s)))
top_g = rules_g.sort_values("confidence", ascending=False).head(5)
display(top_ret[["rule", "support", "confidence", "lift"]].round(3))
top_g[["rule", "support", "confidence", "lift"]].round(3)
""")

code("""
res = {"datasets": info.to_dict("records"), "benchmark": bm.round(5).to_dict("records"),
       "candidates": cand.to_dict("records"),
       "onehot_mb": {"Groceries": round(X_groc.values.nbytes / 2**20, 1), "Online Retail": round(X_ret.values.nbytes / 2**20, 1)},
       "top_retail": top_ret[["rule", "support", "confidence", "lift"]].round(4).to_dict("records"),
       "top_groceries": top_g[["rule", "support", "confidence", "lift"]].round(4).to_dict("records"),
       "versions": {"python": platform.python_version(), "mlxtend": mlxtend.__version__, "pandas": pd.__version__}}
Path("results_arm_performance.json").write_text(json.dumps(res, indent=2))
print("saved results_arm_performance.json")
""")

md("""
## 7. Summary

* All four runs return exactly the same frequent itemsets, so the differences below are only about cost.
* **Time.** The results depend on the implementation as much as on the algorithm. `mlxtend`'s Apriori is
  vectorised NumPy and its FP-Growth is a pure Python tree. ECLAT with integer bitsets is the fastest on the
  long Online Retail baskets.
* **Memory.** Default Apriori uses by far the most memory, and it grows quickly as support falls. This is the
  candidate explosion. FP-Growth's memory grows with the size of its tree. ECLAT stays small because one bitset
  per item is cheap.
* Times are from one laptop (Apple silicon, 16 GB) and will differ elsewhere. The ranking is what matters.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
for c in nb.cells:
    if c.cell_type == "code":
        c.outputs = [o for o in c.outputs if not (o.get("output_type") == "stream" and o.get("name") == "stderr")]
nbf.write(nb, NB)
print("wrote", NB)
