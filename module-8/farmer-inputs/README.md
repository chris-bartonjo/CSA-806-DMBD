# Module 8 Mini-Project: Farmer Input Purchase Analysis

Association rule mining on farm input records to find inputs that smallholder farmers take together, and to propose input bundles. Two algorithms are compared: **Apriori** and **FP-Growth** (both from [mlxtend](https://rasbt.github.io/mlxtend/)).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook farmer_inputs_arm.ipynb      # or: python make_notebook.py (writes and runs the notebook)
```

## Data

[Agri Value-Chain: CSC_307_GRP_13_2026 (Synthetic)](https://www.kaggle.com/datasets/maalejoel/agri-value-chain-csc-307-grp-13-2026-synthetic) on Kaggle (CC BY 4.0), downloaded with `kagglehub` (no login needed). It is a data warehouse for smallholder farmers in the Upper West Region of Ghana, 2021 to 2025. The fact table `fact_input_distribution.csv` copies a *Farm Inputs Distribution Register*: one line per farmer, input and season.

**The records are synthetic.** No real farmer is represented, so the results show the method and the kind of advice it gives, not facts about real farmers. No open transaction-level agro-dealer dataset from Kenya was found.

## Preprocessing

* Quality checks: no missing values, duplicates or zero quantities in the 6,173 lines.
* The farmer key is a Type 2 slowly changing dimension key, so it is mapped back to the stable `farmer_id`.
* Items at two levels: **product** (16 inputs, for example NPK 15-15-15, Urea, Maize seed Obatanpa) and **input family** (9 groups: NPK basal, N top-dress, herbicide, insecticide, and seed for each crop).
* One basket = all inputs one farmer received in one season: **3,437 baskets**, 1.8 inputs on average.

## Results

Settings: minimum support 0.01, rules kept when confidence ≥ 0.40 and lift > 1.2.

* Apriori and FP-Growth return the **same 55 frequent itemsets** (59 at product level). 140 rules, 17 strong.
* **N top-dress → NPK basal**: confidence 1.00, lift 3.64. Every farmer who took urea or ammonium sulphate also took an NPK fertiliser. Only 47% of NPK takers also took top-dress.
* Product level: ammonium sulphate → NPK 15-15-15 (confidence 0.63, lift 4.08); urea goes with both NPK grades (lift about 3.6).
* Most other pairs have lift below 1, for example insecticide with top-dress (0.52) and groundnut with soybean seed (0.57).
* Rules such as *Herbicide + NPK basal → N top-dress* (lift 3.94) look strong, but herbicide alone has lift 0.75 with NPK. Their strength comes from the NPK and top-dress link.

![pair lift](figures/fig4_pair_lift.png)

**Speed.** On this data Apriori is faster than FP-Growth, even when the baskets are copied 100 times (343,700 baskets: 0.015 s against 0.265 s). With only 9 input families and short baskets there is no candidate explosion, and mlxtend's Apriori works on the whole one-hot table at once. FP-Growth's advantage shows on data with many items and long baskets.

![timing](figures/fig2_timing.png)

## Suggested bundles

1. **Cereal fertiliser pack.** NPK basal + N top-dress at about 2 to 1 by weight (median 32.6 and 16.3 kg per acre), paid once and collected in two splits.
2. **Top-dress offer at every NPK sale.** About 503 of 945 NPK takers did not take top-dress.
3. **Matched grades for stock planning.** NPK 15-15-15 with ammonium sulphate or urea, NPK 23-10-5 with urea.
4. **Kept as single offers.** Herbicide, insecticide and seed show no pull towards fertiliser; groundnut and soybean seed are a choice, not a pair.

## Files

| File | What it is |
|---|---|
| `farmer_inputs_arm.ipynb` | The analysis, with outputs |
| `make_notebook.py` | Writes and runs the notebook |
| `results_farmer_inputs.json` | Key numbers (itemsets, rules, timing, quantities per acre) |
| `figures/` | Input support and basket size, timing, rule scatter, pair lift heatmap |
