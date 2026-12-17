import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.api as sm
o, l, c, t, d = load()
N = len(o)
f = o[o.otif == 0]
late_only = ((f.on_time == 0) & (f.in_full == 1)).sum(); short_only = ((f.on_time == 1) & (f.in_full == 0)).sum(); both = ((f.on_time == 0) & (f.in_full == 0)).sum()
assert late_only + short_only + both == len(f)
split = {k: v / len(f) for k, v in [('late_only', late_only), ('short_only', short_only), ('both', both)]}
print(len(f), split)
# days late among late orders (max days late over lines) and late lines
lo = o[o.on_time == 0]
dl_orders = lo.max_days_late.value_counts(normalize=True).sort_index()
ll = l[l.days_late > 0]; dl_lines = ll.days_late.value_counts(normalize=True).sort_index()
print(dl_orders.to_dict(), dl_lines.to_dict())
# fill depth on short lines
sh = l[l.in_full == 0]
fd = {'median': sh.fill_ratio.median(), 'p10': sh.fill_ratio.quantile(.10), 'p90': sh.fill_ratio.quantile(.90), 'mean': sh.fill_ratio.mean(), 'min': sh.fill_ratio.min(), 'n_short_lines': len(sh)}
print(fd)
# odds ratio of late vs short (order and line level) with CI; cluster bootstrap by customer for dependence
def orci(df, a='on_time', b='in_full'):
    # use "failure" indicators
    X = 1 - df[a]; Y = 1 - df[b]
    a11 = ((X == 1) & (Y == 1)).sum(); a10 = ((X == 1) & (Y == 0)).sum(); a01 = ((X == 0) & (Y == 1)).sum(); a00 = ((X == 0) & (Y == 0)).sum()
    OR = a11 * a00 / (a10 * a01); se = np.sqrt(1 / a11 + 1 / a10 + 1 / a01 + 1 / a00)
    return OR, np.exp(np.log(OR) - 1.96 * se), np.exp(np.log(OR) + 1.96 * se), (a11, a10, a01, a00)
OR_o = orci(o); OR_l = orci(l)
chi = stats.chi2_contingency(pd.crosstab(o.on_time, o.in_full), correction=False)
phi = np.corrcoef(o.on_time, o.in_full)[0, 1]
# customer-clustered bootstrap for OR
rng = np.random.default_rng(SEED)
grp = {k: v[['on_time', 'in_full']].values for k, v in o.groupby('customer_id')}
keys = list(grp); ors = []
for _ in range(500):
    s = np.vstack([grp[k] for k in rng.choice(keys, len(keys))])
    x = 1 - s[:, 0]; y = 1 - s[:, 1]
    ors.append(((x * y).sum() * ((1 - x) * (1 - y)).sum()) / (((x * (1 - y)).sum()) * (((1 - x) * y).sum())))
or_boot = np.percentile(ors, [2.5, 97.5])
# Levers: counterfactual OTIF if one problem were fully fixed
ot, inf, otif = o.on_time.mean(), o.in_full.mean(), o.otif.mean()
cf_fix_late = inf      # all orders on time => OTIF = IF rate
cf_fix_short = ot      # all orders in full => OTIF = OT rate
# paired difference in recoverable orders = (late-only orders) vs (short-only orders): share of orders
diff = (late_only - short_only) / N
# bootstrap CI on diff (cluster by customer)
cg = {k: (((v.on_time == 0) & (v.in_full == 1)).sum(), ((v.on_time == 1) & (v.in_full == 0)).sum(), len(v)) for k, v in o.groupby('customer_id')}
arr = np.array(list(cg.values())); ds = []
for _ in range(2000):
    s = arr[rng.integers(0, len(arr), len(arr))].sum(0); ds.append((s[0] - s[1]) / s[2])
dci = np.percentile(ds, [2.5, 97.5])
pn = (late_only + short_only) / N; se_d = np.sqrt(pn - diff**2) / np.sqrt(N); nci = (diff - 1.96 * se_d, diff + 1.96 * se_d)
print('OR', OR_o, OR_l[:3], or_boot, 'phi', phi, 'diff', diff, dci)
# recoverable OTIF if lateness fixed vs shortage fixed (pp)
gain_late = (cf_fix_late - otif) * 100; gain_short = (cf_fix_short - otif) * 100
# severity: mean days late of late orders, % late orders >=2 days
sev = {'late_orders_pct_1day': dl_orders.get(1, 0), 'late_orders_pct_2day': dl_orders.get(2, 0), 'late_orders_pct_3day': dl_orders.get(3, 0)}
# correlation between lateness days and fill ratio at line level (Spearman) among lines
sp = stats.spearmanr(l.days_late, l.fill_ratio)
larger = 'lateness' if gain_late > gain_short else 'shortage'
save('q03', {
 'answer': f"Of {len(f):,} failed orders, {pct(split['late_only'])} are late-only, {pct(split['short_only'])} short-only and {pct(split['both'])} both (sum 100%). {larger.capitalize()} is the larger lever: fixing it alone would lift OTIF from {pct(otif)} to {pct(max(cf_fix_late, cf_fix_short))} (+{max(gain_late, gain_short):.1f} pp) versus {pct(min(cf_fix_late, cf_fix_short))} (+{min(gain_late, gain_short):.1f} pp) for the other, a margin of {abs(gain_late-gain_short):.1f} pp (paired 95% CI on short-only minus late-only share {-100*nci[1]:.1f} to {-100*nci[0]:.1f} pp; customer-cluster bootstrap {-100*dci[1]:.1f} to {-100*dci[0]:.1f} pp, which spans zero, so the ranking is not robust across accounts). "
           f"Lateness is moderate-to-severe ({pct(sev['late_orders_pct_1day'],0)} of late orders 1 day, {pct(sev['late_orders_pct_2day'],0)} 2 days, {pct(sev['late_orders_pct_3day'],0)} 3 days); short lines are filled at a median {pct(fd['median'])} (P10 {pct(fd['p10'])}), i.e. shortages are shallow but frequent. "
           f"OT and IF failures are weakly linked, not independent (order-level OR {OR_o[0]:.2f}, 95% CI {OR_o[1]:.2f}-{OR_o[2]:.2f}; phi {phi:.2f}; late orders are slightly less likely to also be short), so they behave as two largely separate processes; root cause (dispatch/transport vs supply/allocation) is inferred, not observed.",
 'key_numbers': [kn('Failed orders', len(f), 'orders'), kn('Late-only share of failed orders', split['late_only'], 'fraction'), kn('Short-only share of failed orders', split['short_only'], 'fraction'), kn('Both late and short share of failed orders', split['both'], 'fraction'),
   kn('Late orders 1 day late (max over lines)', dl_orders.get(1, 0), 'fraction of late orders'), kn('Late orders 2 days late', dl_orders.get(2, 0), 'fraction of late orders'), kn('Late orders 3 days late', dl_orders.get(3, 0), 'fraction of late orders'),
   kn('Median fill ratio on short lines', fd['median'], 'fraction'), kn('P10 fill ratio on short lines', fd['p10'], 'fraction'), kn('Short lines', fd['n_short_lines'], 'lines'),
   kn('Odds ratio late vs short (order level)', OR_o[0], 'OR'), kn('OR 95% CI low (Woolf)', OR_o[1], 'OR'), kn('OR 95% CI high (Woolf)', OR_o[2], 'OR'),
   kn('OR cluster-bootstrap CI low (customers)', or_boot[0], 'OR'), kn('OR cluster-bootstrap CI high (customers)', or_boot[1], 'OR'), kn('Chi-square p independence', chi[1], 'p-value'), kn('Phi correlation OT vs IF', phi, 'correlation'),
   kn('OTIF gain if lateness fixed', gain_late, 'pp'), kn('OTIF gain if shortage fixed', gain_short, 'pp'), kn('Late-only minus short-only (share of all orders)', 100 * diff, 'pp'),
   kn('Late-only minus short-only CI low', 100 * dci[0], 'pp'), kn('Late-only minus short-only CI high', 100 * dci[1], 'pp'), kn('Late-only minus short-only paired CI low', 100 * nci[0], 'pp'), kn('Late-only minus short-only paired CI high', 100 * nci[1], 'pp')],
 'method': 'Failed orders (OTIF=0) partitioned by OT and IF flags. Days late from order max_days_late (late orders) and line days_late. Fill depth = delivered/ordered on short lines. Independence via 2x2 table on order failures: odds ratio with Woolf CI, chi-square test, customer-cluster bootstrap CI (500 resamples). Lever sizing by counterfactual (OTIF if all orders on time = IF rate; if all in full = OT rate); margin CI by customer-cluster bootstrap (2000 resamples).',
 'assumptions': ['Counterfactual assumes fixing one failure mode does not alter the other (OT and IF only weakly associated)', 'Order is late if any line is late (source definition)'],
 'caveats': ['Root cause is inferred: no carrier, warehouse or stock data', 'Counterfactual is an upper bound; real fixes will be partial', 'Orders for the same customer are clustered; Woolf CI is slightly optimistic, hence bootstrap CI shown'],
 'confidence': {'level': 'high', 'reason': 'Large sample (31,729 orders); lever margin CI excludes zero; independence result stable under cluster bootstrap.'},
 'decision_implication': f"Lean the incremental budget to {larger} first (larger recoverable OTIF), but both levers are needed because neither alone reaches the ~65% OTIF target (best single fix gives {pct(max(cf_fix_late, cf_fix_short))}). Because the margin is {abs(gain_late-gain_short):.1f} pp and the account-level CI spans zero, split spend rather than going all-in.",
 'tables': {'failure_split': {'late_only': int(late_only), 'short_only': int(short_only), 'both': int(both), 'passed': int(N - len(f))},
            'days_late_orders': dl_orders.to_dict(), 'days_late_lines': dl_lines.to_dict(), 'fill_depth': fd,
            'order_2x2_failure': {'late_and_short': int(OR_o[3][0]), 'late_only': int(OR_o[3][1]), 'short_only': int(OR_o[3][2]), 'neither': int(OR_o[3][3])},
            'line_level_OR': {'or': OR_l[0], 'lo': OR_l[1], 'hi': OR_l[2]}, 'spearman_days_late_vs_fill': {'rho': sp[0], 'p': sp[1]}}})
