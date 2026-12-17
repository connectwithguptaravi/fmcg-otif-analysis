# FMCG delivery service levels (OTIF)

Python code behind Ravi Gupta's case study "Delivery Service-Level Analysis for an FMCG Manufacturer".

AtliQ Mart, the problem statement's FMCG manufacturer, supplies 18 SKUs to 35 accounts in 15 retail chains across Surat, Ahmedabad and Vadodara. The orders run from March to August 2022. The analysis measures on-time, in-full and OTIF service against each account's own target, explains why orders fail, and sets a gate for opening another city.

## What is here

| Path | What it does |
| --- | --- |
| `clean.py` | Cleans the six raw tables once: parses dates, fixes category casing, derives lead time, days late and units short. No rows dropped. |
| `analysis/a1/` | The 11 questions answered from a statistics angle (`q01.py` … `q11.py`). |
| `analysis/a2/` | The same 11 questions from a business angle. |
| `analysis/a3/` | The same 11 questions from a data-science angle. |
| `analysis/*/common.py` | Shared loading and test helpers for each set. |
| `charts/make_charts.py` | The 14 charts, from the cleaned data and the chosen answers. |

That's 33 analysis scripts: each of the 11 questions answered three independent ways. Each script writes its answer, numbers, method and caveats to a JSON file next to it.

## Run it

The data isn't included. Put the problem statement's six CSV files in `data/raw/`: `dim_customers.csv`, `dim_products.csv`, `dim_targets_orders.csv`, `dim_date.csv`, `fact_order_lines.csv` and `fact_orders_aggregate.csv`.

```bash
pip install -r requirements.txt
python clean.py
for s in analysis/a*/q*.py; do python "$s"; done
python charts/make_charts.py
```

Run everything from the repository root.
