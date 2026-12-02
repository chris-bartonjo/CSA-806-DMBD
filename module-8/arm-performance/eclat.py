"""ECLAT (Zaki, 2000) with vertical TID sets stored as Python integer bitsets.

Each item gets one integer whose bit i is set when transaction i holds the item. The support of an itemset is the
number of set bits in the AND of its items' bitsets. Itemsets are grown depth first inside each prefix class.
Returns a DataFrame with the same columns as mlxtend (support, itemsets) so the results can be compared.
"""
from math import ceil
import pandas as pd


def eclat(baskets, min_support):
    n = len(baskets)
    min_count = ceil(min_support * n - 1e-9)
    tids = {}
    for i, basket in enumerate(baskets):
        bit = 1 << i
        for item in basket:
            tids[item] = tids.get(item, 0) | bit
    level = sorted(((frozenset([it]), b) for it, b in tids.items() if b.bit_count() >= min_count),
                   key=lambda x: min(x[0]))
    out = []

    def grow(cls):
        for i, (iset, bits) in enumerate(cls):
            out.append((bits.bit_count() / n, iset))
            nxt = []
            for jset, jbits in cls[i + 1:]:
                both = bits & jbits
                if both.bit_count() >= min_count:
                    nxt.append((iset | jset, both))
            if nxt:
                grow(nxt)

    grow(level)
    return pd.DataFrame(out, columns=["support", "itemsets"])
