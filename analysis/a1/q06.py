import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
o, l, c, t, d = load()
M = [('otif', 'otif_target', 'OTIF'), ('on_time', 'ot_target', 'OT'), ('in_full', 'if_target', 'IF')]
tgt = {m: o[tm].mean() for m, tm, _ in M}
# monthly
mon = o.groupby('month').agg(orders=('otif', 'size'), **{m: (m, 'mean') for m, _, _ in M}).reset_index()
for m, _, _ in M:
    mon[m + '_gap_pp'] = 100 * (mon[m] - tgt[m])
print(mon.round(4))
# weekly: Mon-Sun ISO weeks on placement date; partial week = fewer than 7 calendar days of the period inside the week
o['wk_start'] = o.order_placement_date - pd.to_timedelta(o.order_placement_date.dt.weekday, unit='D')
days_in = d.assign(wk=d.date - pd.to_timedelta(d.date.dt.weekday, unit='D')).groupby('wk').size()
wk = o.groupby('wk_start').agg(orders=('otif', 'size'), **{m: (m, 'mean') for m, _, _ in M}).reset_index()
wk['days_in_period'] = wk.wk_start.map(days_in); wk['partial'] = wk.days_in_period < 7
cw = wk[~wk.partial].reset_index(drop=True); cw['t'] = np.arange(len(cw))
print(wk.round(3).to_string())
# order-level volume per day: complete weeks only to avoid partial-week noise
res = {}; fc_tab = {}
H = 4  # holdout weeks
for m, tm, lab in M:
    y = cw[m].values; w = cw.orders.values; X = sm.add_constant(cw.t.values.astype(float))
    ols = sm.WLS(y, X, weights=w).fit()
    hac = sm.WLS(y, X, weights=w).fit(cov_type='HAC', cov_kwds={'maxlags': 2})
    ci = ols.conf_int()[1]; slope = ols.params[1]
    # order-level logistic slope per week (all orders in complete weeks) cluster-free big-sample check
    od = o[o.wk_start.isin(cw.wk_start)].copy(); od['wkt'] = (od.wk_start - cw.wk_start.min()).dt.days / 7
    lg = sm.Logit(od[m], sm.add_constant(od.wkt)).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(od.customer_id)[0]})
    # Mann-Kendall surrogate: Kendall tau
    kt = stats.kendalltau(cw.t, y)
    dw = durbin_watson(ols.resid)
    # holdout validation: fit on first n-H, forecast last H; compare trend model vs mean (level) model
    tr = cw.iloc[:-H]; te = cw.iloc[-H:]
    Xtr = sm.add_constant(tr.t.values.astype(float)); mtr = sm.WLS(tr[m].values, Xtr, weights=tr.orders.values).fit()
    pred_tr = mtr.predict(sm.add_constant(te.t.values.astype(float), has_constant='add'))
    pred_mean = np.full(len(te), np.average(tr[m], weights=tr.orders))
    mae = lambda a, b: float(np.mean(np.abs(a - b))); mape = lambda a, b: float(np.mean(np.abs((a - b) / a)) * 100)
    hold = {'trend_MAE_pp': 100 * mae(te[m].values, pred_tr), 'trend_MAPE_pct': mape(te[m].values, pred_tr), 'mean_MAE_pp': 100 * mae(te[m].values, pred_mean), 'mean_MAPE_pct': mape(te[m].values, pred_mean)}
    # residual sd from holdout-trained model for an honest interval
    sd = np.sqrt(mtr.scale)
    # forward forecast 13 weeks, interval from full-sample WLS prediction interval (unweighted OLS for PI)
    o_ols = sm.OLS(y, X).fit(); fut_t = np.arange(len(cw), len(cw) + 13)
    pr = o_ols.get_prediction(sm.add_constant(fut_t.astype(float), has_constant='add')).summary_frame(alpha=0.05)
    # weeks to reach target
    ub = ci[1] if False else ci
    def weeks_to(sl, icpt):
        cur = icpt + sl * (len(cw) - 1)
        return None if sl <= 0 else float((tgt[m] - cur) / sl)
    cur_fit = ols.params[0] + ols.params[1] * (len(cw) - 1)
    res[m] = {'slope_pp_per_week': 100 * slope, 'ci_lo': 100 * ci[0], 'ci_hi': 100 * ci[1], 'p': ols.pvalues[1], 'logit_OR_per_week': float(np.exp(lg.params['wkt'])),
              'logit_p': float(lg.pvalues['wkt']), 'hac_p': float(hac.pvalues[1]), 'hac_ci_lo': 100 * hac.conf_int()[1][0], 'hac_ci_hi': 100 * hac.conf_int()[1][1], 'kendall_tau': kt[0], 'kendall_p': kt[1], 'durbin_watson': dw, 'holdout': hold,
              'weeks_to_target_point': weeks_to(slope, ols.params[0]), 'weeks_to_target_upper_ci': weeks_to(ci[1], ols.params[0]),
              'fitted_level_last_week': cur_fit, 'target': tgt[m], 'n_weeks': len(cw), 'weekly_sd_pp': 100 * np.std(y, ddof=1),
              'weeks_to_target_upper_ci_exceeds_26wk': (weeks_to(ci[1], ols.params[0]) or 1e9) > 52}
    fc_tab[m] = [{'week_ahead': int(i + 1), 'fcst': float(a), 'lo95': float(b), 'hi95': float(cc)} for i, (a, b, cc) in enumerate(zip(pr['mean'], pr['obs_ci_lower'], pr['obs_ci_upper']))]
    print(m, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[m].items() if k != 'holdout'}, hold)
mon_tab = mon.round(5).to_dict('records'); wk_tab = wk.round(5).to_dict('records')
r = res['otif']
reach = r['weeks_to_target_upper_ci']
save('q06', {
 'answer': f"Service is flat, with no detectable improvement or deterioration: weekly OTIF slope is {r['slope_pp_per_week']:+.2f} pp/week (95% CI {r['ci_lo']:+.2f} to {r['ci_hi']:+.2f}, p={r['p']:.2f}, {r['n_weeks']} complete weeks; implied change over the whole period {r['slope_pp_per_week']*r['n_weeks']:+.1f} pp; order-level logit p={r['logit_p']:.2f}, Kendall p={r['kendall_p']:.2f}); OT slope {res['on_time']['slope_pp_per_week']:+.2f} (p={res['on_time']['p']:.2f}) and IF {res['in_full']['slope_pp_per_week']:+.2f} (p={res['in_full']['p']:.2f}). "
           f"Monthly OTIF stays between {pct(mon.otif.min())} and {pct(mon.otif.max())} against a {pct(tgt['otif'])} target. On trend the target is not reachable: even at the upper end of the slope CI it would take {reach:.0f} weeks (point estimate: {'never' if res['otif']['weeks_to_target_point'] is None else str(round(res['otif']['weeks_to_target_point']))+' weeks'}). "
           f"A 4-week holdout shows level-only and trend forecasts perform similarly (level-only MAPE {r['holdout']['mean_MAPE_pct']:.1f}% vs trend {r['holdout']['trend_MAPE_pct']:.1f}%), and the 95% forecast interval is {pct(fc_tab['otif'][0]['lo95'])}-{pct(fc_tab['otif'][0]['hi95'])} at week 1 and {pct(fc_tab['otif'][-1]['lo95'])}-{pct(fc_tab['otif'][-1]['hi95'])} at week 13 (point {pct(fc_tab['otif'][-1]['fcst'])}); no date can be promised without a structural change. "
           f"Test choice: the headline slope p-value is the WLS one (p={r['p']:.2f}) because the OTIF residuals show no autocorrelation (Durbin-Watson {r['durbin_watson']:.2f}, about 2); the HAC sensitivity p={r['hac_p']:.3f} is lower, but HAC with only {r['n_weeks']} weekly points over-rejects, so it is not preferred. The order-level logit (p={r['logit_p']:.2f}) and Kendall (p={r['kendall_p']:.2f}) agree with WLS.",
 'key_numbers': [kn('OTIF weekly slope', r['slope_pp_per_week'], 'pp/week'), kn('OTIF slope CI low', r['ci_lo'], 'pp/week'), kn('OTIF slope CI high', r['ci_hi'], 'pp/week'), kn('OTIF slope p-value (WLS)', r['p'], 'p-value'), kn('OTIF slope p-value (HAC sensitivity)', r['hac_p'], 'p-value'), kn('OTIF Kendall tau p', r['kendall_p'], 'p-value'),
   kn('OTIF logit OR per week (cluster by account)', r['logit_OR_per_week'], 'odds ratio'), kn('OTIF logit p-value', r['logit_p'], 'p-value'), kn('OT slope', res['on_time']['slope_pp_per_week'], 'pp/week'), kn('OT slope p', res['on_time']['p'], 'p-value'),
   kn('IF slope', res['in_full']['slope_pp_per_week'], 'pp/week'), kn('IF slope p', res['in_full']['p'], 'p-value'), kn('Complete weeks', r['n_weeks'], 'weeks'), kn('Partial weeks excluded from trend', int(wk.partial.sum()), 'weeks'),
   kn('Weeks to OTIF target at upper CI slope', reach, 'weeks'), kn('Network OTIF target', tgt['otif'], 'fraction'), kn('Weekly OTIF SD', r['weekly_sd_pp'], 'pp'),
   kn('Holdout (last 4 wks) OTIF MAE trend', r['holdout']['trend_MAE_pp'], 'pp'), kn('Holdout OTIF MAPE trend', r['holdout']['trend_MAPE_pct'], '%'), kn('Holdout OTIF MAE level-only', r['holdout']['mean_MAE_pp'], 'pp'), kn('Holdout OTIF MAPE level-only', r['holdout']['mean_MAPE_pct'], '%'),
   kn('Fitted OTIF latest week', r['fitted_level_last_week'], 'fraction')],
 'method': 'Monthly and weekly OT/IF/OTIF vs order-weighted network target. Weeks = Monday-Sunday by order placement date; the first (6 days) and last (2 days) weeks are partial and shown but excluded from trend and forecast. Trend: order-weighted WLS of weekly rate on week index with classical SEs (Durbin-Watson reported; Newey-West HAC p-values reported as a sensitivity check, but HAC is anti-conservative with only 25 points), cross-checked with order-level logit slope (SE clustered by account) and Kendall tau. Forecast: linear trend fitted on first n-4 complete weeks (21), validated on last 4 (MAE in pp, MAPE %), compared with level-only baseline; 13-week-ahead OLS 95% prediction interval.',
 'assumptions': ['Linear trend adequate over 26 weeks', 'Weekly rates approximately independent (Durbin-Watson ~2 for OTIF and OT; IF shows some autocorrelation, DW ~1.0, so its p-value is indicative only)', 'Target constant'],
 'caveats': ['Only 6 months: seasonality cannot be assessed or claimed', 'A flat trend is evidence of no detectable improvement within CI width, not proof of no change', 'Holdout is only 4 weeks so MAPE is itself uncertain', 'Forecast intervals ignore structural change (e.g. a recovery plan)'],
 'confidence': {'level': 'high', 'reason': 'Trend is flat with a narrow CI relative to the 36 pp gap to target; conclusion that target is unreachable on trend is robust.'},
 'decision_implication': 'Escalate the recovery plan: nothing in the data shows self-correction, and on trend the target is not reached within a year even under the optimistic slope bound. Do not promise customers or the board a date from this trajectory; promise a date only after a structural fix shows up as a step change in weekly OTIF.',
 'rework_notes': 'Round 1: answer now quotes the week-13 forecast interval (not week-1 limits) and states why WLS p is preferred over the HAC sensitivity p (DW about 2; HAC over-rejects with 25 points). No numbers changed.',
 'tables': {'monthly': mon_tab, 'weekly': wk_tab, 'trend_by_metric': res, 'forecast_13wk': fc_tab}})
# DAX: Weekly OTIF = CALCULATE([OTIF %], ALLEXCEPT(dim_date, dim_date[week_no]))
