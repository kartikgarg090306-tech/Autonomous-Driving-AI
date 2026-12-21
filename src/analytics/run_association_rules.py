"""Apriori association-rule mining for nuScenes future-proximity pair records.
Python-only implementation. These are associations, not causal claims.
Run: python -m src.analytics.run_association_rules
"""
from pathlib import Path
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

ROOT = Path(__file__).resolve().parents[2]
FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "reports" / "results"

def main():
    src = FEATURES / "future_pair_risk_dataset.csv"
    if not src.exists():
        raise FileNotFoundError(f"Missing {src}. Build the future risk dataset first.")
    df = pd.read_csv(src)
    required = {"category_1", "category_2"}
    if not required.issubset(df.columns):
        raise ValueError(f"Expected columns {required}; found {list(df.columns)}")
    risk_col = "risk_name" if "risk_name" in df else "risk_label"
    if risk_col not in df:
        raise ValueError("No risk_name or risk_label target column found.")
    # Each pair observation becomes a transaction of object categories and risk label.
    transactions = []
    for row in df[["category_1", "category_2", risk_col]].fillna("unknown").itertuples(index=False, name=None):
        a, b, risk = map(str, row)
        transactions.append([f"category_1={a}", f"category_2={b}", f"future_risk={risk}"])
    encoder = TransactionEncoder()
    matrix = encoder.fit(transactions).transform(transactions)
    basket = pd.DataFrame(matrix, columns=encoder.columns_)
    itemsets = apriori(basket, min_support=0.005, use_colnames=True, max_len=3)
    if itemsets.empty:
        raise RuntimeError("No frequent itemsets found. Lower min_support and retry.")
    rules = association_rules(itemsets, metric="confidence", min_threshold=0.05)
    rules = rules[rules["antecedents"].apply(len).between(1, 2)]
    rules = rules[rules["consequents"].apply(len) == 1].copy()
    rules["antecedents"] = rules["antecedents"].apply(lambda x: " AND ".join(sorted(x)))
    rules["consequents"] = rules["consequents"].apply(lambda x: " AND ".join(sorted(x)))
    rules = rules.sort_values(["lift", "confidence", "support"], ascending=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "association_rules.csv"
    rules.to_csv(out, index=False)
    itemsets.assign(itemsets=itemsets["itemsets"].apply(lambda x: " AND ".join(sorted(x)))).to_csv(
        RESULTS / "frequent_itemsets.csv", index=False)
    print(f"Rows analysed: {len(df):,}")
    print(f"Frequent itemsets: {len(itemsets):,} | Rules: {len(rules):,}")
    print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(15).to_string(index=False))
    print(f"Saved: {out}")
    print("Support = share of transactions containing both sides; confidence = conditional frequency; lift > 1 means more frequent than baseline.")
    print("Association is not causation. Target is future-proximity proxy risk, not observed crash occurrence.")

if __name__ == "__main__":
    main()
