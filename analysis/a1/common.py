import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
OUT = os.path.dirname(os.path.abspath(__file__))
SEED = 20220301
np.random.seed(SEED)

def load():
    o = pd.read_csv(os.path.join(ROOT, 'data/clean/orders.csv'), parse_dates=['order_placement_date'])
    l = pd.read_csv(os.path.join(ROOT, 'data/clean/order_lines.csv'),
                    parse_dates=['order_placement_date', 'agreed_delivery_date', 'actual_delivery_date'])
    c = pd.read_csv(os.path.join(ROOT, 'data/clean/customers.csv'))
    t = pd.read_csv(os.path.join(ROOT, 'data/clean/targets.csv'))
    d = pd.read_csv(os.path.join(ROOT, 'data/clean/dates.csv'), parse_dates=['date', 'month'])
    return o, l, c, t, d

def wilson(k, n, z=1.96):
    k = np.asarray(k, float); n = np.asarray(n, float)
    p = k / n
    den = 1 + z**2 / n
    ctr = (p + z**2 / (2 * n)) / den
    hw = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return ctr - hw, ctr + hw

def holm(p):
    p = np.asarray(p, float); m = len(p)
    order = np.argsort(p); adj = np.empty(m); run = 0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * p[idx]); adj[idx] = min(1, run)
    return adj

def bh(p):
    p = np.asarray(p, float); m = len(p)
    order = np.argsort(p)[::-1]; adj = np.empty(m); run = 1
    for i, idx in enumerate(order):
        rank = m - i
        run = min(run, p[idx] * m / rank); adj[idx] = run
    return adj

def _clean(x):
    if isinstance(x, dict): return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating, float)):
        return None if (np.isnan(x) or np.isinf(x)) else float(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, (pd.Timestamp,)): return str(x.date())
    return x

def save(qid, d):
    with open(os.path.join(OUT, qid + '.json'), 'w') as f:
        json.dump(_clean(d), f, indent=1)
    print('wrote', qid + '.json')

def kn(name, value, unit, period='1 Mar - 30 Aug 2022'):
    return {'name': name, 'value': value, 'unit': unit, 'period': period}

def pct(x, d=1): return f"{100*x:.{d}f}%"
