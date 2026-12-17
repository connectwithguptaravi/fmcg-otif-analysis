import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.formula.api as smf
o, l, c, t, d = load()
o['date'] = o.order_placement_date
# agreed delivery date at order level (all lines of an order share the agreed date)
ad = l.groupby('order_id').agreed_delivery_date.first(); o['agreed'] = o.order_id.map(ad)
M = ['otif', 'on_time', 'in_full']
day = d[['date']].copy()
g = o.groupby('date').agg(orders=('otif', 'size'), lines=('n_lines', 'sum'), units=('order_qty', 'sum'), **{m: (m, 'mean') for m in M}).reset_index()
day = day.merge(g, on='date', how='left'); assert day.orders.notna().all() and len(day) == 183
day['weekday'] = day.date.dt.day_name()
print(day.orders.describe(), day.weekday.value_counts().iloc[0])
# volume measured as orders per day by placement date; also units and by agreed (delivery-due) date
# due-day alignment: outcomes of the orders DUE (agreed delivery date) on each day, not of orders placed that day
dd = o.groupby('agreed').agg(due_orders=('otif', 'size'), **{'due_' + m: (m, 'mean') for m in M})
day = day.merge(dd, left_on='date', right_index=True, how='left')
# due volume complete only when placement+delivery window inside data: drop first day (no 1..3 day lag from earlier orders) -> keep days >= Mar 4 and <= Aug 30 (full lag window)
day['due_complete'] = (day.date >= '2022-03-04')
# Aug 29-30 are the cut-off days of the extract (118 and 63 orders vs mean ~173): treated as truncated, excluded from headline tests, kept in sensitivity
day['trunc'] = day.date >= '2022-08-29'
day_all = day.copy(); day = day[~day.trunc].reset_index(drop=True)
sens_all = {m: {'pearson_r': float(stats.pearsonr(day_all.orders, day_all[m])[0]), 'p': float(stats.pearsonr(day_all.orders, day_all[m])[1]), 'spearman_rho': float(stats.spearmanr(day_all.orders, day_all[m])[0])} for m in M}
# correlations
corr = {}
for vol in ['orders', 'units', 'due_orders']:
    sub = day if vol != 'due_orders' else day[day.due_complete & (day.date <= '2022-08-27')]
    for m in M:
        ycol = m if vol != 'due_orders' else 'due_' + m   # due-day volume is paired with OT/IF/OTIF of the orders due that day
        pr = stats.pearsonr(sub[vol], sub[ycol]); sr = stats.spearmanr(sub[vol], sub[ycol])
        n = len(sub); z = np.arctanh(pr[0]); ci = np.tanh([z - 1.96 / np.sqrt(n - 3), z + 1.96 / np.sqrt(n - 3)])
        corr[f'{vol}~{m}'] = {'n_days': n, 'pearson_r': pr[0], 'p': pr[1], 'ci_lo': ci[0], 'ci_hi': ci[1], 'spearman_rho': sr[0], 'spearman_p': sr[1]}
        corr[f'{vol}~{m}']['p_holm_across_9'] = None
ks = list(corr); ph = holm([corr[k]['p'] for k in ks])
for k, v in zip(ks, ph): corr[k]['p_holm_across_9'] = v
for k, v in corr.items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
# partial: control for weekday (volume residual), OLS of daily rate on volume + weekday weighted by orders
reg = {}
for m in M:
    f = smf.wls(f'{m} ~ orders + C(weekday)', day, weights=day.orders).fit(cov_type='HC1')
    reg[m] = {'slope_pp_per_100_orders': 100 * 100 * f.params['orders'], 'ci_lo': 100 * 100 * f.conf_int().loc['orders', 0], 'ci_hi': 100 * 100 * f.conf_int().loc['orders', 1], 'p': f.pvalues['orders']}
sd_ = day[day.due_complete & (day.date <= '2022-08-27')]
dreg = {}
for m in M:
    f = smf.wls(f'due_{m} ~ due_orders + C(weekday)', sd_, weights=sd_.due_orders).fit(cov_type='HC1')
    dreg[m] = {'slope_pp_per_100_due_orders': 100 * 100 * f.params['due_orders'], 'ci_lo': 100 * 100 * f.conf_int().loc['due_orders', 0], 'ci_hi': 100 * 100 * f.conf_int().loc['due_orders', 1], 'p': f.pvalues['due_orders']}
print('due-day weekday-adjusted', dreg, 'n', len(sd_))
# order-level: logit with customer FE + weekday + daily volume, cluster by day
o = o.merge(day[['date', 'orders']].rename(columns={'orders': 'day_vol'}), on='date')   # inner join drops truncated days
o['vol100'] = (o.day_vol - o.day_vol.mean()) / 100
lg = {}
for m in M:
    fm = smf.logit(f'{m} ~ vol100 + C(weekday) + C(customer_id)', o).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(o.date)[0]})
    lg[m] = {'OR_per_100_orders': float(np.exp(fm.params['vol100'])), 'ci': [float(x) for x in np.exp(fm.conf_int().loc['vol100'])], 'p': float(fm.pvalues['vol100'])}
# high-volume days (top decile) vs rest
thr = day.orders.quantile(0.9); hi = day[day.orders >= thr]; lo = day[day.orders < thr]
hv = {m: {'top_decile_rate': float(np.average(hi[m], weights=hi.orders)), 'rest_rate': float(np.average(lo[m], weights=lo.orders)), 'welch_p': float(stats.ttest_ind(hi[m], lo[m], equal_var=False).pvalue)} for m in M}
# weekday differences: order-level chi-square (naive) + daily-rate Kruskal and ANOVA
wk = {}
order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
for m in M:
    ct = pd.crosstab(o.weekday, o[m]); chi = stats.chi2_contingency(ct)
    kw = stats.kruskal(*[day.loc[day.weekday == w, m] for w in order])
    lev = stats.levene(*[day.loc[day.weekday == w, m] for w in order])
    wk[m] = {'chi2_p_order_level': chi[1], 'kruskal_p_daily': kw.pvalue, 'rates': {w: float(o.loc[o.weekday == w, m].mean()) for w in order}, 'max_minus_min_pp': 100 * (max(o.groupby('weekday')[m].mean()) - min(o.groupby('weekday')[m].mean())), 'levene_p': lev.pvalue}
wv = day.groupby('weekday').orders.agg(['mean', 'std', 'min', 'max']).reindex(order)
wv_kw = stats.kruskal(*[day.loc[day.weekday == w, 'orders'] for w in order]).pvalue
print(reg, lg, hv, {m: (wk[m]['chi2_p_order_level'], wk[m]['kruskal_p_daily']) for m in M}, wv_kw)
rr = corr['orders~otif']; ro = corr['orders~on_time']; ri = corr['orders~in_full']; rdue = corr['due_orders~on_time']; rdue_if = corr['due_orders~in_full']; rdue_ot_f = corr['due_orders~otif']
sd_v = day.orders.std()
ot_per_sd = reg['on_time']['slope_pp_per_100_orders'] * sd_v / 100
save('q09', {
 'answer': f"All 183 days were computed (mean {day_all.orders.mean():.0f} orders/day); the 2 extract cut-off days (29-30 Aug, {int(day_all.orders.iloc[-2])} and {int(day_all.orders.iloc[-1])} orders) are excluded from headline tests as truncated, leaving {len(day)} days (SD {sd_v:.0f}, range {int(day.orders.min())}-{int(day.orders.max())}). "
           f"Busier placement days are later: volume vs OT r={ro['pearson_r']:+.2f} (95% CI {ro['ci_lo']:+.2f} to {ro['ci_hi']:+.2f}, Holm p={ro['p_holm_across_9']:.1g}; Spearman {ro['spearman_rho']:+.2f}), about {ot_per_sd:+.1f} pp OT per +1 SD of daily orders (weekday-adjusted; top-decile days OT {pct(hv['on_time']['top_decile_rate'])} vs {pct(hv['on_time']['rest_rate'])}). "
           f"The dispatch side shows the same link once the outcome is aligned to the due date: days with more orders due have lower OT of those orders (r={rdue['pearson_r']:+.2f}, 95% CI {rdue['ci_lo']:+.2f} to {rdue['ci_hi']:+.2f}, Holm p={rdue['p_holm_across_9']:.1g}, {rdue['n_days']} due days; weekday-adjusted {dreg['on_time']['slope_pp_per_100_due_orders']:+.1f} pp OT per +100 due orders), so a dispatch-capacity mechanism is consistent with the data though not observed. "
           f"This does not reach OTIF (placement-day r={rr['pearson_r']:+.2f}, p={rr['p']:.2f}; due-day r={rdue_ot_f['pearson_r']:+.2f}, Holm p={rdue_ot_f['p_holm_across_9']:.2f}). IF moves the other way: on placement days the link is not significant after Holm correction across 9 tests (r={ri['pearson_r']:+.2f}, raw p={ri['p']:.2f}, Holm p={ri['p_holm_across_9']:.2f}); on due days it is (r={rdue_if['pearson_r']:+.2f}, Holm p={rdue_if['p_holm_across_9']:.2f}), and the opposite OT and IF movements offset, so OTIF is flat. "
           f"Weekday differences are not significant (Kruskal p: OTIF {wk['otif']['kruskal_p_daily']:.2f}, OT {wk['on_time']['kruskal_p_daily']:.2f}, IF {wk['in_full']['kruskal_p_daily']:.2f}). "
           f"Verdict: a modest lateness-on-busy-days signal exists on both placement and due days, but daily volume is tight (CV {100*sd_v/day.orders.mean():.0f}%) and OTIF does not move; ask the warehouse for slot and truck counts on the 10 busiest due days before funding capacity, and pilot targeted dispatch cut-offs on forecast busy days. Capacity is not observed directly.",
 'key_numbers': [kn('Days computed', len(day_all), 'days'), kn('Days in headline tests (excl. 2 truncated cut-off days)', len(day), 'days'), kn('Mean orders per day', day.orders.mean(), 'orders'), kn('SD orders per day', sd_v, 'orders'), kn('Min orders per day (headline days)', day.orders.min(), 'orders'), kn('Max orders per day', day.orders.max(), 'orders'),
   kn('Pearson r volume vs OT', ro['pearson_r'], 'r'), kn('OT r CI low', ro['ci_lo'], 'r'), kn('OT r CI high', ro['ci_hi'], 'r'), kn('p volume vs OT', ro['p'], 'p-value'), kn('Holm p volume vs OT (9 tests)', ro['p_holm_across_9'], 'p-value'), kn('Spearman rho volume vs OT', ro['spearman_rho'], 'rho'),
   kn('OT change per +100 orders/day (weekday-adj WLS)', reg['on_time']['slope_pp_per_100_orders'], 'pp'), kn('OT slope CI low', reg['on_time']['ci_lo'], 'pp'), kn('OT slope CI high', reg['on_time']['ci_hi'], 'pp'), kn('OT change per +1 SD orders/day', ot_per_sd, 'pp'),
   kn('OT odds ratio per +100 orders (account FE logit, day-clustered)', lg['on_time']['OR_per_100_orders'], 'odds ratio'), kn('OT top-decile volume days', hv['on_time']['top_decile_rate'], 'fraction'), kn('OT other days', hv['on_time']['rest_rate'], 'fraction'),
   kn('Pearson r volume vs OTIF', rr['pearson_r'], 'r'), kn('p volume vs OTIF', rr['p'], 'p-value'), kn('Pearson r volume vs IF', ri['pearson_r'], 'r'), kn('p volume vs IF', ri['p'], 'p-value'),
   kn('r orders due on day vs OT of those orders', rdue['pearson_r'], 'r'), kn('Due-day r CI low', rdue['ci_lo'], 'r'), kn('Due-day r CI high', rdue['ci_hi'], 'r'), kn('p orders due vs OT of those orders', rdue['p'], 'p-value'), kn('Holm p due-day OT (9 tests)', rdue['p_holm_across_9'], 'p-value'), kn('Due days in test', rdue['n_days'], 'days'), kn('Due-day OT change per +100 due orders (weekday-adj)', dreg['on_time']['slope_pp_per_100_due_orders'], 'pp'), kn('Holm p volume vs IF (9 tests)', ri['p_holm_across_9'], 'p-value'), kn('Due-day r vs OTIF', rdue_ot_f['pearson_r'], 'r'), kn('Due-day r vs IF', rdue_if['pearson_r'], 'r'),
   kn('Sensitivity incl. truncated days: r volume vs OT', sens_all['on_time']['pearson_r'], 'r'), kn('Sensitivity incl. truncated days: r volume vs OTIF', sens_all['otif']['pearson_r'], 'r'),
   kn('Weekday OTIF Kruskal p (daily)', wk['otif']['kruskal_p_daily'], 'p-value'), kn('Weekday OT Kruskal p', wk['on_time']['kruskal_p_daily'], 'p-value'), kn('Weekday IF Kruskal p', wk['in_full']['kruskal_p_daily'], 'p-value'), kn('Weekday volume Kruskal p', wv_kw, 'p-value'),
   kn('OTIF best-worst weekday gap', wk['otif']['max_minus_min_pp'], 'pp')],
 'method': 'Daily table for all 183 calendar days (volume = orders placed that day; units and orders due on the agreed delivery date, paired with OT/IF/OTIF of those due orders; due days restricted to 4 Mar-27 Aug where the full lead-time window is in the extract). 29-30 Aug have 118 and 63 orders vs ~173 mean (extract cut-off), so headline tests use the other 181 days; results incl. them are in sensitivity. Pearson (Fisher-z CI) and Spearman correlations of volume with daily OT/IF/OTIF, Holm over 9 tests; weekday-adjusted weighted regression (HC1 SE); order-level logit with account FE and weekday dummies, SEs clustered by day; top-decile vs other days (Welch); weekday differences by chi-square (order level) and Kruskal-Wallis (daily rates).',
 'assumptions': ['Orders placed in a day proxy workload; orders due that day checked as the dispatch-side proxy', '29-30 Aug are truncated by the extract, not genuine low-volume days (an inference from volume of 63 and 118 vs a tight 150-195 range)', 'Days independent after weekday adjustment'],
 'caveats': ['Capacity is not observed: no warehouse, pick, dock or truck data', 'Volume range is narrow (CV about 5%), extreme peaks cannot be tested', 'OT falls with both placement-day and due-day volume; the dispatch/picking mechanism is a hypothesis, not observed', 'Six months only; no holiday calendar; correlation is not causation'],
 'confidence': {'level': 'medium', 'reason': 'OT-volume link is statistically strong and robust to Spearman, regression and logit, but the mechanism is unclear and volume range is narrow; OTIF and weekday nulls are robust.'},
 'decision_implication': 'Do not fund peak-day capacity yet: OTIF and IF do not degrade on busy days and no weekday differs. The OT penalty on busy days (placement and due) justifies asking the warehouse for slot and truck counts on the 10 busiest due days, and a low-cost trial of earlier cut-offs or order smoothing on forecast busy days, measured on weekly OT and OTIF.',
 'rework_notes': 'Round 1: due-day check redone at the correct grain (orders due per day vs OT/IF/OTIF of those orders, 4 Mar-27 Aug) and included in the Holm family; mechanism wording revised accordingly; placement-day IF link now reported as not significant after Holm (p=0.06) while due-day IF is significant (Holm p=0.01) and offsets OT in OTIF.',
 'tables': {'due_day_weekday_adjusted': dreg, 'daily': day_all.assign(date=day_all.date.dt.strftime('%Y-%m-%d')).round(5).drop(columns=['due_complete']).to_dict('records'), 'correlations': corr, 'sensitivity_all_183_days': sens_all, 'weekday_adjusted_regression': reg, 'order_level_logit_per_100_orders': lg, 'top_decile': hv, 'weekday': wk, 'weekday_volume': wv.round(2).to_dict('index')}})
# DAX: Daily OTIF = CALCULATE([OTIF %], ALLEXCEPT(dim_date, dim_date[date])); Daily Orders = COUNTROWS(fact_orders_aggregate)
