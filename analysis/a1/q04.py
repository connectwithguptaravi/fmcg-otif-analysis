import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.formula.api as smf
o, l, c, t, d = load()
l['category'] = l.category.str.strip().str.title()
assert set(l.category.unique()) == {'Dairy', 'Food', 'Beverages'}, l.category.unique()
tot_short = l.units_short.sum(); tot_ord = l.order_qty.sum()
def summ(g):
    n = len(g); k = g.in_full.sum(); lo, hi = wilson(k, n)
    return pd.Series({'lines': n, 'lifr': k / n, 'lifr_lo': float(lo), 'lifr_hi': float(hi), 'units_ordered': g.order_qty.sum(), 'units_short': g.units_short.sum(),
                      'vofr': g.delivered_qty.sum() / g.order_qty.sum(), 'share_of_short_units': g.units_short.sum() / tot_short})
sku = l.groupby(['product_id', 'product_name', 'category']).apply(summ).reset_index().sort_values('units_short', ascending=False)
sku['cum_share'] = sku.share_of_short_units.cumsum()
cat = l.groupby('category').apply(summ).reset_index().sort_values('units_short', ascending=False)
cat['cum_share'] = cat.share_of_short_units.cumsum()
assert sku.units_short.sum() == tot_short and sku.lines.sum() == len(l) and cat.units_short.sum() == tot_short
assert abs((sku.lifr * sku.lines).sum() / len(l) - l.in_full.mean()) < 1e-12
print(sku[['product_name', 'category', 'lines', 'lifr', 'vofr', 'units_short', 'cum_share']].round(3).to_string())
print(cat.round(3).to_string())
# tests: chi-square (lines indep) and cluster-robust (by order) logit Wald test; kruskal for fill ratio
tests = {}
for name, col in [('sku', 'product_name'), ('category', 'category')]:
    ct = pd.crosstab(l[col], l.in_full); chi = stats.chi2_contingency(ct)
    cramer = np.sqrt(chi[0] / (len(l) * (min(ct.shape) - 1)))
    m = smf.logit(f'in_full ~ C({col})', l).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(l.order_id)[0]})
    names = [n for n in m.params.index if n != 'Intercept']
    R = np.zeros((len(names), len(m.params))); 
    for i, nme in enumerate(names): R[i, list(m.params.index).index(nme)] = 1
    w = m.wald_test(R, scalar=True)
    kw = stats.kruskal(*[g.fill_ratio.values for _, g in l.groupby(col)])
    tests[name] = {'chi2': chi[0], 'df': chi[2], 'p_chi2': chi[1], 'cramers_v': cramer, 'wald_cluster_stat': float(w.statistic), 'p_wald_cluster': float(w.pvalue), 'kruskal_fill_ratio_p': kw.pvalue}
    print(name, tests[name])
# account-adjusted SKU test: logit with account fixed effects, LR test for 17 df (cluster-Wald with 35 clusters unreliable), plus order-clustered Wald
m0 = smf.logit('in_full ~ C(customer_id)', l).fit(disp=0)
m1 = smf.logit('in_full ~ C(customer_id) + C(product_name)', l).fit(disp=0)
lr = 2 * (m1.llf - m0.llf); df_fe = int(m1.df_model - m0.df_model); p_lr_fe = float(stats.chi2.sf(lr, df_fe))
m1c = smf.logit('in_full ~ C(customer_id) + C(product_name)', l).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(l.order_id)[0]})
nm = [n for n in m1c.params.index if 'product_name' in n]
R = np.zeros((len(nm), len(m1c.params)))
for i, n_ in enumerate(nm): R[i, list(m1c.params.index).index(n_)] = 1
wfe = m1c.wald_test(R, scalar=True)
tests['sku_account_fe'] = {'lr_stat': lr, 'df': df_fe, 'p_lr': p_lr_fe, 'wald_order_cluster_stat': float(wfe.statistic), 'p_wald_order_cluster': float(wfe.pvalue)}
print('account-FE SKU test', tests['sku_account_fe'])
# VOFR CI by order-cluster bootstrap for category and for top SKUs
rng = np.random.default_rng(SEED)
oid = pd.factorize(l.order_id)[0]; nO = oid.max() + 1
def boot_vofr(mask, B=300):
    ordq = np.bincount(oid[mask], weights=l.order_qty.values[mask], minlength=nO); dq = np.bincount(oid[mask], weights=l.delivered_qty.values[mask], minlength=nO)
    out = []
    for _ in range(B):
        idx = rng.integers(0, nO, nO); out.append(dq[idx].sum() / ordq[idx].sum())
    return np.percentile(out, [2.5, 97.5])
cat['vofr_lo'] = 0.0; cat['vofr_hi'] = 0.0
for i, r in cat.iterrows():
    ci = boot_vofr((l.category == r.category).values); cat.loc[i, 'vofr_lo'] = ci[0]; cat.loc[i, 'vofr_hi'] = ci[1]
# top-3 vs rest, pairwise: SKU LIFR vs pooled rest with Holm
pw = []
for _, r in sku.iterrows():
    sub = l.product_id == r.product_id
    tb = pd.crosstab(sub, l.in_full); pw.append(stats.chi2_contingency(tb)[1])
sku['p_vs_rest'] = pw; sku['p_vs_rest_holm'] = holm(pw)
n80 = int((sku.cum_share < 0.8).sum() + 1); n50 = int((sku.cum_share < 0.5).sum() + 1)
top = sku.head(5)
mx = sku.sort_values('lifr').iloc[0]; mn = sku.sort_values('lifr').iloc[-1]
sig_sku = int((sku.p_vs_rest_holm < 0.05).sum())
worst_cat = cat.sort_values('lifr').iloc[0]
save('q04', {
 'answer': f"Network LIFR is {pct(l.in_full.mean())} and VOFR {pct(l.delivered_qty.sum()/tot_ord)}; {int(tot_short):,} units are short. {n50} SKUs carry 50% and {n80} SKUs 80% of units short (top: {', '.join(top.product_name.head(3))}); Dairy alone is {pct(cat.share_of_short_units.max(),0)} of units short. "
           f"The Pareto is mainly volume-driven: SKU LIFR spans only {pct(mx.lifr)} ({mx.product_name}) to {pct(mn.lifr)} ({mn.product_name}), a {100*(mn.lifr-mx.lifr):.1f} pp spread. Unadjusted, the SKU differences are not significant (order-clustered Wald p={tests['sku']['p_wald_cluster']:.2f}; chi-square p={tests['sku']['p_chi2']:.2f}), but customers differ in baseline LIFR and SKU mix; with account fixed effects the SKU effect is detectable (LR test {tests['sku_account_fe']['df']} df p={tests['sku_account_fe']['p_lr']:.3f}; order-clustered p={tests['sku_account_fe']['p_wald_order_cluster']:.3f}). So SKU spread is small but not zero, although {sig_sku} SKUs differ individually from the rest after Holm (Cramer V {tests['sku']['cramers_v']:.3f}). "
           f"Category differences are also {'significant' if tests['category']['p_wald_cluster']<0.05 else 'not significant'} ({'; '.join(f'{r.category} LIFR {pct(r.lifr)}, VOFR {pct(r.vofr)}' for _, r in cat.iterrows())}; Wald p={tests['category']['p_wald_cluster']:.2f}), so put safety stock and allocation first where units are largest (Dairy Milk/Curd/Butter) rather than treating any SKU as a worse performer.",
 'key_numbers': [kn('Network LIFR', l.in_full.mean(), 'fraction'), kn('Network VOFR', l.delivered_qty.sum() / tot_ord, 'fraction'), kn('Units short', tot_short, 'units'), kn('Lines', len(l), 'lines'),
   kn('SKUs for 50% of units short', n50, 'SKUs'), kn('SKUs for 80% of units short', n80, 'SKUs'), kn('Top SKU share of units short', sku.share_of_short_units.iloc[0], 'fraction'),
   kn('Lowest SKU LIFR', mx.lifr, 'fraction'), kn('Highest SKU LIFR', mn.lifr, 'fraction'), kn('SKU LIFR Wald p (cluster by order, unadjusted)', tests['sku']['p_wald_cluster'], 'p-value'), kn('SKU LIFR account-FE LR p (17 df)', tests['sku_account_fe']['p_lr'], 'p-value'), kn('SKU LIFR account-FE order-clustered Wald p', tests['sku_account_fe']['p_wald_order_cluster'], 'p-value'), kn('Category LIFR Wald p (cluster by order)', tests['category']['p_wald_cluster'], 'p-value'),
   kn('SKUs differing from rest (Holm 5%)', sig_sku, 'of 18'), kn('SKU Cramers V', tests['sku']['cramers_v'], 'effect size'), kn('Category Cramers V', tests['category']['cramers_v'], 'effect size')],
 'method': 'Line grain. LIFR = lines in full/lines; VOFR = sum delivered / sum ordered; units short = ordered - delivered. SKU Pareto by units short with cumulative share. Tests: chi-square on in_full by SKU/category; logit with SE clustered by order and joint Wald test (lines within an order are not independent); Kruskal-Wallis on fill ratio of all lines; per-SKU vs rest chi-square with Holm. Account-adjusted SKU test: logit with account fixed effects, likelihood-ratio test of SKU terms (17 df; preferred over cluster-Wald with only 35 accounts), repeated with order-clustered Wald. Wilson CIs for LIFR, order-cluster bootstrap (300) CIs for category VOFR. Category casing normalised.',
 'assumptions': ['Units short measure allocation need in units, not money', 'Lines are the sampling unit with order clustering handled by cluster-robust SEs'],
 'caveats': ['Units-short ranking is confounded with SKU order volume; use LIFR for failure propensity', 'No stock/inventory data so safety-stock size cannot be computed, only priority order', 'Account-FE test shows a small SKU effect (about 4.5 pp spread) but no individual SKU is separable after Holm and 95% CIs overlap; do not rank SKUs as reliable/unreliable from it'],
 'confidence': {'level': 'medium', 'reason': 'Reconciles exactly and tests are clear, but SKU effects may partly reflect customer/order mix and no stock data exists.'},
 'decision_implication': 'Allocate safety stock and allocation priority down the units-short Pareto (the SKUs reaching 50% cumulative share first), because units short follow volume; failure propensity differs only slightly across SKUs (small but detectable after account adjustment, no individual SKU separable), so for a new city the full range carries similar fill risk and range choice should follow volume, not past SKU reliability.',
 'rework_notes': 'Round 1: added account fixed-effects SKU test (LR 17 df and order-clustered Wald); restated that SKU failure propensity is small but not zero rather than uniform. Per-SKU Holm, Pareto, category results unchanged.',
 'tables': {'sku': sku.round(5).to_dict('records'), 'category': cat.round(5).to_dict('records'), 'tests': tests}})
# DAX: LIFR = DIVIDE(SUM(fact_order_lines[in_full]), COUNTROWS(fact_order_lines)); VOFR = DIVIDE(SUM([delivery_qty]), SUM([order_qty]))
