import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.api as sm
import statsmodels.formula.api as smf
o, l, c, p, t, d = load()
M = ['on_time','in_full','otif']; TG={'on_time':'ot_target','in_full':'if_target','otif':'otif_target'}
# monthly
mon = o.groupby('month').agg(orders=('otif','size'), **{m:(m,'mean') for m in M}, **{TG[m]:(TG[m],'mean') for m in M})
for m in M:
    mon[m+'_gap_pp']=(mon[m]-mon[TG[m]])*100
    lo,hi = wilson(o.groupby('month')[m].sum(), o.groupby('month').size()); mon[m+'_lo']=lo; mon[m+'_hi']=hi
print(mon.round(4).T)
# weekly: ISO weeks (Mon-Sun) from dates.csv week_no; partial weeks flagged by number of placement days covered
dd = d.copy(); dd['dow']=dd.date.dt.dayofweek
wk_days = dd.groupby('week_no').size()
o['wk'] = o.week_no
wk = o.groupby('wk').agg(orders=('otif','size'), **{m:(m,'mean') for m in M}, **{TG[m]:(TG[m],'mean') for m in M}).join(wk_days.rename('days'))
wk['partial'] = wk.days<7
print(wk[['days','orders','otif','partial']])
full = wk[~wk.partial].copy(); full['t']=np.arange(len(full))
# trend: order-level logistic on week index (full weeks) + weekly OLS with HAC, Theil-Sen as robust check
trend = {}
fo = o[o.wk.isin(full.index)].copy(); fo['t']=fo.wk.map(dict(zip(full.index, full.t)))
for m in M:
    y=full[m]; X=sm.add_constant(full.t)
    ols = sm.OLS(y,X).fit(cov_type='HAC', cov_kwds={'maxlags':2})
    sl, ic, lo_ts, hi_ts = stats.theilslopes(y, full.t)
    lg = smf.logit(f'{m} ~ t', data=fo).fit(disp=0, cov_type='cluster', cov_kwds={'groups':fo.customer_id})
    mk = stats.kendalltau(full.t, y)
    # DW to check autocorrelation
    from statsmodels.stats.stattools import durbin_watson
    trend[m]=dict(slope_pp_per_week=ols.params['t']*100, lo=ols.conf_int().loc['t',0]*100, hi=ols.conf_int().loc['t',1]*100, p=ols.pvalues['t'], theil_sen_pp_wk=sl*100, ts_lo=lo_ts*100, ts_hi=hi_ts*100, kendall_p=mk.pvalue,
                  logit_OR_per_week=float(np.exp(lg.params['t'])), logit_p=float(lg.pvalues['t']), dw=float(durbin_watson(ols.resid)), n_weeks=len(full), mean_rate=y.mean())
print(pd.DataFrame(trend).T)
# holdout forecast: train first n-4 full weeks, test last 4 full weeks; compare linear trend vs flat mean
H=4; hold={}
for m in M:
    tr=full.iloc[:-H]; te=full.iloc[-H:]
    X=sm.add_constant(tr.t); f=sm.OLS(tr[m],X).fit()
    pr=f.get_prediction(sm.add_constant(te.t, has_constant='add')).summary_frame(alpha=0.05)
    flat=tr[m].mean()
    mape=float(np.mean(np.abs(pr['mean']-te[m])/te[m])*100); mae=float(np.mean(np.abs(pr['mean']-te[m]))*100)
    mape_f=float(np.mean(np.abs(flat-te[m])/te[m])*100); mae_f=float(np.mean(np.abs(flat-te[m]))*100)
    cover=float(np.mean((te[m]>=pr.obs_ci_lower)&(te[m]<=pr.obs_ci_upper)))
    hold[m]=dict(MAPE_trend=mape, MAE_pp_trend=mae, MAPE_flat=mape_f, MAE_pp_flat=mae_f, interval_coverage=cover, n_test=H)
print(pd.DataFrame(hold).T)
# forecast full-sample, 13 weeks ahead, interval; when is target reached?
fc={}
tgt_w = {m: float(o[TG[m]].mean()) for m in M}
for m in M:
    X=sm.add_constant(full.t); f=sm.OLS(full[m],X).fit()
    fut=pd.DataFrame({'const':1.0,'t':np.arange(len(full), len(full)+26)})
    pr=f.get_prediction(fut).summary_frame(alpha=0.05)
    s=trend[m]['slope_pp_per_week']/100
    # weeks to target at point slope; upper CI slope
    cur=f.params['const']+f.params['t']*(len(full)-1)
    wk_pt = (tgt_w[m]-cur)/s if s>0 else np.inf
    hi_slope=trend[m]['hi']/100; wk_opt=(tgt_w[m]-cur)/hi_slope if hi_slope>0 else np.inf
    fc[m]=dict(current_fit=cur, target=tgt_w[m], weeks_to_target_point=wk_pt, weeks_to_target_optimistic_upperCI=wk_opt, fc_26w_mean=pr['mean'].iloc[-1], fc_26w_lo=pr.obs_ci_lower.iloc[-1], fc_26w_hi=pr.obs_ci_upper.iloc[-1])
print(pd.DataFrame(fc).T)
t_ = trend['otif']
reach = np.isfinite(fc['otif']['weeks_to_target_optimistic_upperCI']) and fc['otif']['weeks_to_target_optimistic_upperCI']<104
sig_any = any(trend[m]['p']<0.05 for m in M)
save('q06',
 answer=(f"Service is flat, not improving: weekly OTIF slope is {t_['slope_pp_per_week']:+.2f}pp/week (95% CI {t_['lo']:+.2f} to {t_['hi']:+.2f}, p={t_['p']:.2f}, {t_['n_weeks']} full weeks); OT slope {trend['on_time']['slope_pp_per_week']:+.2f} (p={trend['on_time']['p']:.2f}), IF {trend['in_full']['slope_pp_per_week']:+.2f} (p={trend['in_full']['p']:.2f}). "
         f"Monthly OTIF stays {mon.otif.min()*100:.1f}-{mon.otif.max()*100:.1f}% against a ~{tgt_w['otif']*100:.0f}% target. "
         f"On trend the target is {'not reachable in any plannable horizon' if not reach else 'reachable only in the long run'}: even at the optimistic upper-CI slope it would take about {fc['otif']['weeks_to_target_optimistic_upperCI']:.0f} weeks ({fc['otif']['weeks_to_target_optimistic_upperCI']/52:.0f} years); the holdout check (4 weeks, MAPE {hold['otif']['MAPE_trend']:.1f}%, MAE {hold['otif']['MAE_pp_trend']:.1f}pp) shows the flat level is stable, so no date can be promised; escalate the recovery plan rather than hold."),
 key_numbers=[kn('Weekly OTIF slope',t_['slope_pp_per_week'],'pp/week'),kn('OTIF slope 95% CI',[t_['lo'],t_['hi']],'pp/week'),kn('OTIF slope p (HAC)',t_['p'],'p'),kn('Theil-Sen OTIF slope',t_['theil_sen_pp_wk'],'pp/week'),kn('OT slope',trend['on_time']['slope_pp_per_week'],'pp/week'),kn('IF slope',trend['in_full']['slope_pp_per_week'],'pp/week'),
   kn('Monthly OTIF range',[mon.otif.min(),mon.otif.max()],'fraction'),kn('Full weeks used',t_['n_weeks'],'weeks'),kn('Holdout MAPE OTIF (trend model, last 4 weeks)',hold['otif']['MAPE_trend'],'%'),kn('Holdout MAE OTIF',hold['otif']['MAE_pp_trend'],'pp'),kn('Holdout MAPE OTIF (flat mean)',hold['otif']['MAPE_flat'],'%'),
   kn('26-week-ahead OTIF forecast 95% interval',[fc['otif']['fc_26w_lo'],fc['otif']['fc_26w_hi']],'fraction','forecast'),kn('Weeks to target at optimistic upper-CI slope',fc['otif']['weeks_to_target_optimistic_upperCI'],'weeks','forecast')],
 method="Monthly and weekly rates vs order-weighted targets (Wilson CIs monthly). Partial weeks (<7 placement days: first week starting Tue 1 Mar and last ending Tue 30 Aug) are shown but excluded from trend and forecast. Trend: OLS of weekly rate on week index with HAC (Newey-West, 2 lags) SEs, plus Theil-Sen, Kendall tau and an order-level logistic with account-clustered SEs. Forecast: linear trend trained on all but last 4 full weeks, validated on the 4 held out weeks (MAPE, MAE, 95% prediction interval coverage) against a flat-mean benchmark; then refit on all full weeks for a 26-week range. Time to target = (target - current fit)/slope, point and at upper CI slope.",
 assumptions=["Linear trend over a 6-month window; no seasonality claim possible (no prior year)","Target = order-weighted mean of own targets (constant ~65% OTIF)"],
 caveats=["Only 24 full weeks; holdout of 4 weeks is a weak validation, so intervals are indicative","Extrapolating a statistically flat trend gives wide intervals","Weekly rates are order-placement based, not delivery based"],
 confidence={'level':'high' if not sig_any else 'medium','reason':'Slope CI is tight around zero with n=%d weeks and ~1.3k orders/week; forecast validation limited to a 4-week holdout.'%t_['n_weeks']},
 decision_implication="Escalate: there is no underlying improvement to wait for; do not commit a target date to customers or the board on current trajectory. Re-run weekly after interventions start.",
 tables={'monthly':mon.reset_index().round(5).to_dict('records'),'weekly':wk.reset_index().round(5).to_dict('records'),'trend':trend,'holdout':hold,'forecast':fc})
