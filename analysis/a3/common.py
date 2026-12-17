import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = os.path.dirname(os.path.abspath(__file__))
np.random.seed(42)
def load():
    o = pd.read_csv(f'{ROOT}/data/clean/orders.csv', parse_dates=['order_placement_date', 'month'])
    l = pd.read_csv(f'{ROOT}/data/clean/order_lines.csv', parse_dates=['order_placement_date','agreed_delivery_date','actual_delivery_date','month'])
    c = pd.read_csv(f'{ROOT}/data/clean/customers.csv')
    p = pd.read_csv(f'{ROOT}/data/clean/products.csv')
    t = pd.read_csv(f'{ROOT}/data/clean/targets.csv')
    d = pd.read_csv(f'{ROOT}/data/clean/dates.csv', parse_dates=['date','month'])
    return o, l, c, p, t, d
def wilson(k, n, z=1.959964):
    k = np.asarray(k, float); n = np.asarray(n, float)
    p = k / n; den = 1 + z**2 / n
    ctr = (p + z**2 / (2*n)) / den
    hw = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / den
    return ctr - hw, ctr + hw
def holm(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * p[idx]); adj[idx] = min(1, run)
    return adj
def bh(p):
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)[::-1]
    adj = np.empty(m); run = 1
    for i, idx in enumerate(order):
        rank = m - i; run = min(run, p[idx]*m/rank); adj[idx] = run
    return adj
def _c(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return None if np.isnan(x) else float(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, np.ndarray): return [_c(v) for v in x.tolist()]
    if isinstance(x, (pd.Timestamp,)): return str(x.date())
    if isinstance(x, dict): return {str(k): _c(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_c(v) for v in x]
    if isinstance(x, float) and np.isnan(x): return None
    return x
def kn(name, value, unit, period='1 Mar - 30 Aug 2022 (orders placed)'):
    return {'name': name, 'value': _c(value), 'unit': unit, 'period': period}
def write(qid, **kw):
    with open(f'{OUT}/{qid}.json', 'w') as f:
        json.dump(_c(kw), f, indent=1)
    print(json.dumps(_c({k: kw[k] for k in ('answer','key_numbers') if k in kw}), indent=1))
def r(x, n=3): return round(float(x), n)
