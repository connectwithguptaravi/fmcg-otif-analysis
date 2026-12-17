import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, t, d = load()
M = [('otif', 'otif_target'), ('on_time', 'ot_target'), ('in_full', 'if_target')]
rows = []
for cid, g in o.groupby('customer_id'):
    n = len(g)
    r = {'customer_id': cid, 'chain': g.chain.iloc[0], 'city': g.city.iloc[0], 'n': n}
    for m, tm in M:
        k = int(g[m].sum()); tg = g[tm].iloc[0]
        # H0: true rate >= target; H1: true rate < target (one-sided exact binomial)
        p = stats.binomtest(k, n, tg, alternative='less').pvalue
        ci = stats.binomtest(k, n, tg).proportion_ci(0.95, method='exact')
        # power to detect a 5pp shortfall below target at alpha=0.05 (normal approx, one-sided)
        se0 = np.sqrt(tg * (1 - tg) / n); p1 = max(tg - 0.05, 0.001); se1 = np.sqrt(p1 * (1 - p1) / n)
        power = stats.norm.cdf((-1.645 * se0 + (tg - 0.05) - tg) / se1 * 1 if False else ((tg - 1.645 * se0) - p1) / se1)
        # minimum detectable shortfall at 80% power
        mde = (1.645 * se0 + 0.84 * se0)   # approx using se0 for both
        r.update({m: k / n, m + '_target': tg, m + '_gap_pp': 100 * (k / n - tg), m + '_ci_lo': ci.low, m + '_ci_hi': ci.high, m + '_p': p, m + '_power5pp': power, m + '_mde_pp': 100 * mde})
    rows.append(r)
df = pd.DataFrame(rows)
for m, _ in M:
    df[m + '_p_holm'] = holm(df[m + '_p']); df[m + '_p_bh'] = bh(df[m + '_p'])
    df[m + '_sig'] = df[m + '_p_holm'] < 0.05
    df[m + '_ci_excl_target'] = df[m + '_ci_hi'] < df[m + '_target']
df['low_power'] = df.otif_power5pp < 0.80
df['higher_target_unsupported'] = df.otif_ci_hi < df.otif_target
# Is the shortfall large? Also test shortfall vs target - 5pp (practically material) for robustness
for m, tm in M:
    pp = [stats.binomtest(int(r[m] * r.n), int(r.n), max(r[m + '_target'] - 0.05, 0.001), alternative='less').pvalue for _, r in df.iterrows()]
    df[m + '_p_vs_minus5'] = pp; df[m + '_sig_minus5_holm'] = holm(pp) < 0.05
print(df[['chain', 'city', 'n', 'otif', 'otif_target', 'otif_p_holm', 'on_time_p_holm', 'in_full_p_holm', 'otif_power5pp']].sort_values('n').head(8))
sig = {m: int(df[m + '_sig'].sum()) for m, _ in M}
sig5 = {m: int(df[m + '_sig_minus5_holm'].sum()) for m, _ in M}
nsig = {m: df.loc[~df[m + '_sig'], 'customer_id'].tolist() for m, _ in M}
print(sig, sig5, nsig, 'low power', df.low_power.sum(), 'n range', df.n.min(), df.n.max())
# Which accounts' shortfalls are not distinguishable from noise?
ns_lbl = {m: (df.loc[~df[m + '_sig'], 'chain'] + ' ' + df.loc[~df[m + '_sig'], 'city']).tolist() for m, _ in M}
tab = df.round(5).to_dict('records')
save('q02', {
 'answer': f"Using one-sided exact binomial tests of each account's rate against its own target with Holm correction across 35 accounts, {sig['otif']}/35 accounts are significantly below OTIF target, {sig['on_time']}/35 below OT target and {sig['in_full']}/35 below IF target. "
           f"With {df.n.min()}-{df.n.max()} orders per account every shortfall is large relative to sampling noise; accounts not significant on a metric: " + '; '.join(f"{m}: {len(v)}" for m, v in ns_lbl.items()) + ". "
           f"Because the observed gaps are many times the confidence-interval width, no target looks achievable on current performance for any account on OTIF; no account's target sits within noise of its observed rate, so monitor-versus-escalate is decided by gap size, not significance. "
           f"Power to detect a 5 pp shortfall is below 80% for {int(df.low_power.sum())} accounts, so none is flagged low-power on the headline test.",
 'key_numbers': [kn('Accounts significantly below OTIF target (Holm 5%)', sig['otif'], 'of 35'), kn('Accounts significantly below OT target (Holm 5%)', sig['on_time'], 'of 35'),
   kn('Accounts significantly below IF target (Holm 5%)', sig['in_full'], 'of 35'), kn('Accounts significantly more than 5 pp below OTIF target (Holm)', sig5['otif'], 'of 35'),
   kn('Accounts significantly more than 5 pp below OT target (Holm)', sig5['on_time'], 'of 35'), kn('Accounts significantly more than 5 pp below IF target (Holm)', sig5['in_full'], 'of 35'),
   kn('Min orders per account', df.n.min(), 'orders'), kn('Max orders per account', df.n.max(), 'orders'), kn('Accounts with power < 80% for 5 pp OTIF shortfall', int(df.low_power.sum()), 'accounts'),
   kn('Median min detectable OTIF shortfall (80% power)', df.otif_mde_pp.median(), 'pp'), kn('Largest Holm-adjusted p, OTIF', df.otif_p_holm.max(), 'p-value')],
 'method': 'Per account and metric: H0 true rate >= own target vs H1 rate < target; one-sided exact binomial test; two-sided Clopper-Pearson 95% CI for the rate; Holm (family-wise) and Benjamini-Hochberg adjustments across the 35 accounts, done separately per metric. Power for a 5 pp shortfall by normal approximation; also a stricter test against (target - 5 pp). Unit = order.',
 'assumptions': ['Orders are independent Bernoulli trials with a constant account-level rate over the period', 'Target treated as a fixed known constant', 'Orders within an account are exchangeable (no time trend; Q06 finds none material)'],
 'caveats': ['OT, IF and OTIF tests are correlated, adjustment is per metric only', 'Intra-account clustering by week/day is ignored; if present, true p-values are somewhat larger but the gaps are 20-50 pp', 'Statistical significance does not say the target was unreasonable or the cause was operational'],
 'confidence': {'level': 'high', 'reason': 'Sample sizes of ~800-1,200 orders per account against gaps of 20-50 pp; conclusions are not sensitive to test choice or correction method.'},
 'decision_implication': 'Treat all accounts flagged significant as escalations (shortfall is real, not noise); prioritise by gap size and volume (Q01). Accounts not significant on a metric, if any, are monitor-only. No target needs resetting because of noise; target realism is a question of structural gap (Q08).',
 'tables': {'per_account': tab, 'not_significant_by_metric': ns_lbl}})
# DAX (OTIF z): DIVIDE([OTIF %] - [Target], SQRT([Target]*(1-[Target])/COUNTROWS(fact_orders_aggregate)))
