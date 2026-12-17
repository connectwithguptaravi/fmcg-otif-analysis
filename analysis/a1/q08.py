import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, t, d = load()
tg = o.groupby('customer_id').agg(ot_t=('ot_target', 'first'), if_t=('if_target', 'first'), otif_t=('otif_target', 'first'), n=('otif', 'size'), chain=('chain', 'first'), city=('city', 'first'))
def scenario(grace_days, fill_tol):
    ot = (l.days_late <= grace_days).astype(int); inf = (l.fill_ratio >= 1 - fill_tol - 1e-12).astype(int)
    df = pd.DataFrame({'order_id': l.order_id, 'ot': ot, 'if': inf}); df['otif'] = df.ot * df['if']
    og = df.groupby('order_id').min().reindex(o.order_id).reset_index(drop=True)
    og['customer_id'] = o.customer_id.values
    return og
def evaluate(name, gd, ft):
    og = scenario(gd, ft); res = {'scenario': name, 'grace_days': gd, 'fill_tol': ft}
    for m, tm in [('otif', 'otif_t'), ('ot', 'ot_t'), ('if', 'if_t')]:
        a = og.groupby('customer_id')[m].agg(['sum', 'size']); rate = a['sum'] / a['size']
        res[m] = og[m].mean()
        res[m + '_accounts_meet_point'] = int((rate >= tg[tm]).sum())
        p = np.array([stats.binomtest(int(a.loc[i, 'sum']), int(a.loc[i, 'size']), tg.loc[i, tm], alternative='less').pvalue for i in a.index])
        res[m + '_accounts_not_sig_below'] = int((holm(p) >= 0.05).sum())
        res[m + '_mean_gap_pp'] = 100 * float((rate - tg[tm]).mean())
    lo, hi = wilson(og.otif.sum(), len(og)); res['otif_ci'] = [float(lo), float(hi)]
    res['otif_gain_pp'] = 0.0
    return res
sc = [evaluate('Strict', 0, 0.0), evaluate('1-day grace', 1, 0.0), evaluate('95% fill tolerance', 0, 0.05), evaluate('1-day grace + 95% fill', 1, 0.05)]
for r in sc: r['otif_gain_pp'] = 100 * (r['otif'] - sc[0]['otif'])
# stretch scenarios: what it would take to reach targets
ext = [evaluate('2-day grace', 2, 0.0), evaluate('90% fill tolerance', 0, 0.10), evaluate('2-day grace + 90% fill', 2, 0.10), evaluate('3-day grace + 80% fill (no failure possible)', 3, 0.25)]
for r in ext: r['otif_gain_pp'] = 100 * (r['otif'] - sc[0]['otif'])
S = pd.DataFrame(sc); E = pd.DataFrame(ext)
print(S.round(4).T); print(E.round(4).T)
# share of failures marginal
f = o[o.otif == 0]
late_l = l[l.days_late > 0]; short_l = l[l.in_full == 0]
share_line = {'late_lines_1day': float((late_l.days_late == 1).mean()), 'short_lines_lt5pct': float((short_l.fill_ratio >= 0.95).mean())}
# order level: failure is marginal if recoverable under the combined tolerance
og_b = scenario(1, 0.05); og_b['order_id'] = o.order_id.values
failed_ids = o.otif == 0
rec = og_b.loc[failed_ids.values, 'otif'].mean()
rec_g = scenario(1, 0).loc[failed_ids.values, 'otif'].mean(); rec_f = scenario(0, 0.05).loc[failed_ids.values, 'otif'].mean()
# failed orders where ALL failing causes marginal, by cause: late orders whose max_days_late==1
late_o = o[o.on_time == 0]; late_o_1 = float((late_o.max_days_late == 1).mean())
ok_short = l.assign(sh=(l.in_full == 0)).groupby('order_id').agg(minfill=('fill_ratio', 'min'))
short_o = o[o.in_full == 0].merge(ok_short, left_on='order_id', right_index=True); short_o_lt5 = float((short_o.minfill >= 0.95).mean())
# severe: >=2 days late or fill <90%
sev_late = float((late_o.max_days_late >= 2).mean()); sev_short = float((short_o.minfill < 0.90).mean())
# 95% CI for recovery share by cluster bootstrap over accounts
rng = np.random.default_rng(SEED)
tmp = pd.DataFrame({'cid': o.customer_id.values[failed_ids.values], 'r': og_b.loc[failed_ids.values, 'otif'].values})
gg = tmp.groupby('cid').r.agg(['sum', 'size']).values
bs = [(lambda s: s[0] / s[1])(gg[rng.integers(0, len(gg), len(gg))].sum(0)) for _ in range(2000)]
rec_ci = np.percentile(bs, [2.5, 97.5])
base = S.iloc[0]; both = S.iloc[3]; best_ext = E.iloc[2]
net_t = o.otif_target.mean()
print('rec', rec, rec_ci, share_line, late_o_1, short_o_lt5, sev_late, sev_short)
save('q08', {
 'answer': f"Misses are mostly severe, not marginal. Network OTIF moves only from {pct(base.otif)} (strict) to {pct(S.iloc[1].otif)} with a 1-day grace, {pct(S.iloc[2].otif)} with a 95% fill tolerance, and {pct(both.otif)} with both (+{both.otif_gain_pp:.1f} pp), still {100*(net_t-both.otif):.0f} pp below the {pct(net_t)} network target; accounts meeting own OTIF target go {int(base.otif_accounts_meet_point)} -> {int(both.otif_accounts_meet_point)} of 35 (OT target alone: {int(base.ot_accounts_meet_point)} -> {int(both.ot_accounts_meet_point)}). "
           f"Only {pct(rec)} of failed orders (95% CI {pct(rec_ci[0])}-{pct(rec_ci[1])}) are recoverable under both tolerances; among late orders {pct(late_o_1,0)} are exactly 1 day late, but {pct(sev_late,0)} are 2-3 days late, and {pct(short_o_lt5,0)} of short orders have every short line within 5% (short lines are filled {pct(short_l.fill_ratio.min(),0)}-{pct(short_l.fill_ratio.max(),0)}, so a 95% tolerance recovers only {pct(share_line['short_lines_lt5pct'],0)} of short lines). "
           f"Recommendation: keep the strict definition; relaxing it would hide, not fix, the problem. Current targets (about {pct(net_t,0)} OTIF) are out of reach under any single moderate tolerance and are only met on average under a much looser definition (2-day grace + 90% fill gives {pct(best_ext.otif)}, {int(best_ext.otif_accounts_meet_point)}/35 accounts at target); reset targets only as a staged glide-path tied to measured improvement, not as a definition change.",
 'key_numbers': [kn('Strict network OTIF', base.otif, 'fraction'), kn('1-day grace OTIF', S.iloc[1].otif, 'fraction'), kn('95% fill tolerance OTIF', S.iloc[2].otif, 'fraction'), kn('1-day grace + 95% fill OTIF', both.otif, 'fraction'),
   kn('OTIF gain 1-day grace + 95% fill', both.otif_gain_pp, 'pp'), kn('OTIF 95% CI low (combined)', both.otif_ci[0], 'fraction'), kn('OTIF 95% CI high (combined)', both.otif_ci[1], 'fraction'),
   kn('Accounts meeting OTIF target, strict', base.otif_accounts_meet_point, 'of 35'), kn('Accounts meeting OTIF target, 1-day grace', S.iloc[1].otif_accounts_meet_point, 'of 35'), kn('Accounts meeting OTIF target, 95% fill', S.iloc[2].otif_accounts_meet_point, 'of 35'),
   kn('Accounts meeting OTIF target, both', both.otif_accounts_meet_point, 'of 35'), kn('Share of failed orders recoverable under both tolerances', rec, 'fraction'), kn('Recovery share CI low', rec_ci[0], 'fraction'), kn('Recovery share CI high', rec_ci[1], 'fraction'),
   kn('Failed orders recoverable by 1-day grace only', rec_g, 'fraction'), kn('Failed orders recoverable by 95% fill only', rec_f, 'fraction'),
   kn('Late orders exactly 1 day late', late_o_1, 'fraction'), kn('Short orders with every short line >= 95% filled', short_o_lt5, 'fraction'), kn('Late orders 2-3 days late', sev_late, 'fraction'), kn('Short orders with a line < 90% filled', sev_short, 'fraction'),
   kn('Late lines exactly 1 day', share_line['late_lines_1day'], 'fraction'), kn('Short lines within 5%', share_line['short_lines_lt5pct'], 'fraction'),
   kn('OTIF with 2-day grace + 90% fill', best_ext.otif, 'fraction'), kn('Accounts meeting OTIF target, 2-day grace + 90% fill', best_ext.otif_accounts_meet_point, 'of 35')],
 'method': 'Scenarios applied at line level (on time if days_late <= grace; in full if delivered/ordered >= 1 - tolerance), order flags = min of line flags, as in the source. Per scenario: network OT/IF/OTIF with Wilson CI; number of accounts whose point rate is >= own target, and number not significantly below it (one-sided exact binomial, Holm). Share of failed orders recoverable and marginal-vs-severe split; recovery share CI by account-cluster bootstrap (2000). Extended scenarios show what relaxations would be needed.',
 'assumptions': ['Grace/tolerance are applied uniformly to all accounts and metrics', 'Customers would accept the relaxed definition (no customer-side data)', 'Early deliveries on time as in the source'],
 'caveats': ['Scenario analysis is arithmetic on observed data, not a forecast of behaviour change', 'Customers may change behaviour if the definition changes (e.g. less pressure to improve)', 'No contract or financial data; cannot say what targets customers would accept'],
 'confidence': {'level': 'high', 'reason': 'Direct recomputation on the full population; conclusion (misses are not marginal) holds across all four scenarios.'},
 'decision_implication': f"Keep the strict OTIF definition: a 1-day grace plus 95% fill tolerance lifts OTIF only to {pct(both.otif)} and gets {int(both.otif_accounts_meet_point)}/35 accounts to target. Reset targets with customers only through a staged glide-path; open the conversation using the strict figure ({pct(base.otif)}) and the achievable-first-step.",
 'tables': {'scenarios': S.round(5).to_dict('records'), 'extended_scenarios': E.round(5).to_dict('records'), 'failure_marginality': {'late_orders_1day': late_o_1, 'short_orders_lt5pct': short_o_lt5, 'late_orders_2_3days': sev_late, 'short_orders_below_90pct': sev_short}}})
# DAX: OT 1-day grace line flag = IF([days_late] <= 1, 1, 0) ; In-full 95% = IF(DIVIDE([delivery_qty],[order_qty]) >= 0.95, 1, 0)
