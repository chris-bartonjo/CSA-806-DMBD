# Module 8 Assignment: Apriori, FP-Growth and ECLAT, Time and Memory

Apriori, FP-Growth and ECLAT are run on two retail transaction datasets in Python, checked to give the same frequent itemsets, and compared on execution time and peak memory over a range of minimum support values.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook arm_performance.ipynb      # or: python make_notebook.py (writes and runs the notebook, a few minutes)
```

## Data

Both are public Kaggle datasets downloaded with `kagglehub` (no login needed).

| Dataset | Basket | Baskets | Items | Items per basket |
|---|---|---:|---:|---:|
| [Groceries](https://www.kaggle.com/datasets/heeraldedhia/groceries-dataset) | one member on one date | 14,963 | 167 | 2.54 |
| [Online Retail](https://www.kaggle.com/datasets/carrie1/ecommerce-data) (UCI, UK gift shop 2010 to 2011) | one invoice | 19,773 | 3,994 | 26.14 |

Online Retail cleaning: cancelled invoices, zero or negative quantity or price, missing descriptions and non-product stock codes (postage, bank charges, fees) are removed.

## Implementations

* **Apriori** and **FP-Growth** from [mlxtend](https://rasbt.github.io/mlxtend/) 0.25. Apriori is run in default mode and with `low_memory=True`.
* **ECLAT** in [`eclat.py`](eclat.py), written for this task: one Python integer per item used as a bitset of transaction IDs, support = set bits after an AND, depth-first growth inside each prefix class.

All four runs return **exactly the same itemsets and supports** on both datasets. Time is the best of 3 runs; peak memory is measured in a separate run with `tracemalloc` (which also tracks NumPy arrays). Results are from one Apple silicon laptop with 16 GB.

## Results

![time and memory](figures/fig1_time_memory.png)

Online Retail, seconds (best of 3) and peak MB:

| Min support | Itemsets | Apriori | Apriori (low memory) | FP-Growth | ECLAT |
|---|---:|---|---|---|---|
| 0.05 | 33 | 0.016 s, 30 MB | 0.226 s, 8.8 MB | 0.262 s, 4.8 MB | 0.099 s, 8.7 MB |
| 0.03 | 141 | 0.058 s, 490 MB | 0.592 s, 8.9 MB | 0.350 s, 26 MB | 0.103 s, 8.7 MB |
| 0.02 | 382 | 1.29 s, 2,538 MB | 1.18 s, 8.9 MB | 0.648 s, 53 MB | 0.122 s, 8.8 MB |
| 0.01 | 1,874 | not run (memory) | 3.41 s, 9.2 MB | 1.53 s, 106 MB | 0.253 s, 9.3 MB |

* **Default Apriori** is the fastest at high support but its memory explodes as support falls: at 0.02 there are 300 frequent items and 44,850 candidate pairs, and mlxtend checks all candidates of one size in one True/False block (baskets × candidates × size). Its time at 0.02 varied between runs (0.29 to 1.29 s) because of the 2.5 GB allocation.
* **Low-memory Apriori** keeps memory flat but is the slowest.
* **FP-Growth** makes no candidates; its memory grows with the tree. mlxtend's version is plain Python, so it is slower than ECLAT here.
* **ECLAT** is the fastest at low support on the long Online Retail baskets and uses little memory.
* On the small, sparse Groceries data all four finish in under 0.1 s; default Apriori still peaks at 472 MB at support 0.001.

The strongest Online Retail rules are matched product lines (for example the Regency teacups in different colours, lift about 16), which shows the itemsets make sense.

## Files

| File | What it is |
|---|---|
| `arm_performance.ipynb` | The analysis, with outputs |
| `make_notebook.py` | Writes and runs the notebook |
| `eclat.py` | ECLAT with integer bitsets |
| `results_arm_performance.json` | All timings, memory peaks, candidate counts and top rules |
| `figures/` | Time and memory plots, itemsets per support level |
