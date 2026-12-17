import os, sys, json
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
D = ROOT + '/data/clean/'
OUT = ROOT + '/analysis/a2/'
SEED = 42
np.random.seed(SEED)

def load():
    o = pd.read_csv(D+'orders.csv', parse_dates=['order_placement_date'])
    l = pd.read_csv(D+'order_lines.csv', parse_dates=['order_placement_date','agreed_delivery_date','actual_delivery_date'])
    c = pd.read_csv(D+'customers.csv')
    p = pd.read_csv(D+'products.csv')
    t = pd.read_csv(D+'targets.csv')
    d = pd.read_csv(D+'dates.csv', parse_dates=['date','month'])
    return o, l, c, p, t, d

def wilson(k, n, z=1.96):
    k = np.asarray(k, float); n = np.asarray(n, float)
    p = k/n
    den = 1+z*z/n
    ctr = (p+z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return ctr-half, ctr+half

def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float); n = len(p)
    order = np.argsort(p); ranked = p[order]*n/np.arange(1, n+1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n); out[order] = np.minimum(adj, 1)
    return out

def holm(p):
    p = np.asarray(p, float); n = len(p)
    order = np.argsort(p); adj = np.maximum.accumulate((n-np.arange(n))*p[order])
    out = np.empty(n); out[order] = np.minimum(adj, 1)
    return out

def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return None if np.isnan(x) else float(x)
    if isinstance(x, float): return None if np.isnan(x) else x
    if isinstance(x, (pd.Timestamp,)): return str(x.date())
    if isinstance(x, np.bool_): return bool(x)
    return x

def kn(name, value, unit, period='1 Mar-30 Aug 2022 orders'):
    return {'name': name, 'value': value, 'unit': unit, 'period': period}

def save(q, **kw):
    with open(f'{OUT}{q}.json', 'w') as f:
        json.dump(clean(kw), f, indent=1)
    print(json.dumps(clean({k: kw[k] for k in ('answer','key_numbers','confidence') if k in kw}), indent=1))
