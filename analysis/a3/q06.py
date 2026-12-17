import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from common import _c
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
o, l, c, p, t, d = load()
tg = {m:o[f].mean() for m,f in [('OT','ot_target'),('IF','if_target'),('OTIF','otif_target')]}
M = {'OT':'on_time','IF':'in_full','OTIF':'otif'}
# monthly
mon = o.groupby('month').agg(orders=('otif','size'), OT=('on_time','mean'), IF=('in_full','mean'), OTIF=('otif','mean'), **{f'{k}_t':(v2,'mean') for k,v2 in [('OT','ot_target'),('IF','if_target'),('OTIF','otif_target')]}).reset_index()
# weekly: partial-week handling by calendar days present in the placement-date window
o['wk'] = o.order_placement_date.dt.to_period('W-SUN').dt.start_time   # Mon-Sun weeks
days = o.groupby('wk').order_placement_date.nunique()
wk = o.groupby('wk').agg(orders=('otif','size'), OT=('on_time','mean'), IF=('in_full','mean'), OTIF=('otif','mean'), **{f'{k}_t':(v2,'mean') for k,v2 in [('OT','ot_target'),('IF','if_target'),('OTIF','otif_target')]})
wk['days'] = days; wk['complete'] = wk.days==7
full = wk[wk.complete].copy(); full['t'] = np.arange(len(full))
print(wk[['orders','days','OTIF']].iloc[[0,1,-2,-1]], 'full weeks', len(full))
# p-chart anomaly lens (weekly OTIF, 3-sigma around overall mean)
pbar = full.OTIF.mean(); sig = np.sqrt(pbar*(1-pbar)/full.orders)
full['ooc'] = (full.OTIF>pbar+3*sig)|(full.OTIF<pbar-3*sig)
# trend per metric: order-level logistic slope per week (all orders, time in weeks) + OLS on weekly full-week rates (HC3)
o['tw'] = (o.order_placement_date - o.order_placement_date.min()).dt.days/7
tr = {}
for m,f in M.items():
    lg = sm.Logit(o[f], sm.add_constant(o[['tw']])).fit(disp=0, cov_type='cluster', cov_kwds={'groups': o.customer_id})
    b, se = lg.params['tw'], lg.bse['tw']
    ols = sm.OLS(full[m], sm.add_constant(full.t)).fit(cov_type='HC3')
    sl = ols.params['t']*100; ci = ols.conf_int().loc['t'].values*100
    # slope pp/week from linear probability on orders (cluster robust)
    lpm = sm.OLS(o[f], sm.add_constant(o[['tw']])).fit(cov_type='cluster', cov_kwds={'groups': o.customer_id})
    tr[m] = dict(ols_slope_pp_wk=sl, ols_ci_lo=ci[0], ols_ci_hi=ci[1], ols_p=ols.pvalues['t'], logit_OR_per_wk=np.exp(b), logit_p=lg.pvalues['tw'], lpm_slope_pp_wk=lpm.params['tw']*100, lpm_lo=lpm.conf_int().loc['tw',0]*100, lpm_hi=lpm.conf_int().loc['tw',1]*100, lpm_p=lpm.pvalues['tw'], latest=full[m].iloc[-4:].mean(), target=tg[m])
    # autocorr check
    tr[m]['dw'] = float(sm.stats.durbin_watson(ols.resid))
    # weeks to target on the upper CI slope
    need = tg[m]-full[m].iloc[-4:].mean()
    tr[m]['weeks_to_target_at_slope_upper'] = (need*100/ci[1]) if ci[1]>0 else None
    tr[m]['weeks_to_target_at_slope_point'] = (need*100/sl) if sl>0 else None
# forecast validation: holdout last 4 full weeks, OTIF; models: mean, linear trend, damped Holt, naive last
h = 4; y = full.OTIF.values; trn, tst = y[:-h], y[-h:]
def fc_mean(a,h): return np.repeat(a.mean(),h)
def fc_naive(a,h): return np.repeat(a[-1],h)
def fc_lin(a,h):
    x = np.arange(len(a)); b = np.polyfit(x,a,1); return np.polyval(b, np.arange(len(a),len(a)+h))
def fc_holt(a,h): return ExponentialSmoothing(a, trend='add', damped_trend=True, initialization_method='estimated').fit().forecast(h)
mods = {'mean':fc_mean,'naive_last':fc_naive,'linear_trend':fc_lin,'damped_holt':fc_holt}
val = {}
for k,fn in mods.items():
    pr = np.asarray(fn(trn,h)); val[k] = dict(MAE_pp=np.mean(np.abs(pr-tst))*100, MAPE_pct=np.mean(np.abs(pr-tst)/tst)*100)
# rolling-origin (expanding window, 1..4-step) for more robust MAE
ro = {k:[] for k in mods}
for s in range(12, len(y)-h+1):
    for k,fn in mods.items():
        pr = np.asarray(fn(y[:s],h)); ro[k].append(np.mean(np.abs(pr-y[s:s+h])))
for k in mods: val[k]['rolling_origin_MAE_pp'] = np.mean(ro[k])*100
best = min(val, key=lambda k: val[k]['rolling_origin_MAE_pp'])
# 12-week forecast from the chosen simple model, interval from empirical residual sd (weekly) + parameter uncertainty via bootstrap of weekly residuals around trend
H = 12; x = np.arange(len(y)); b = np.polyfit(x,y,1); res = y-np.polyval(b,x)
rng = np.random.default_rng(42); sims=[]
for _ in range(2000):
    yy = np.polyval(b,x)+rng.choice(res,len(y)); bb = np.polyfit(x,yy,1)
    sims.append(np.polyval(bb, np.arange(len(y),len(y)+H)) + rng.choice(res,H))
sims = np.array(sims); lo, mid, hi = np.percentile(sims,[2.5,50,97.5],axis=0)
reach_prob = float((sims.max(axis=1)>=tg['OTIF']).mean())
# holdout coverage of interval sd-based
print(json.dumps(_c(val),indent=1)); print(json.dumps(_c(tr['OTIF']),indent=1)); print('ooc weeks', int(full.ooc.sum()), 'of', len(full), 'best', best, 'reach prob', reach_prob, 'forecast', mid[-1], lo[-1], hi[-1])
w1 = wk.reset_index(); w1['wk'] = w1.wk.astype(str); w1['complete'] = w1.complete.astype(int)
tO = tr['OTIF']
write('q06',
 answer=f"Service is flat, not improving: weekly OTIF slope is {tO['ols_slope_pp_wk']:+.2f}pp/week (95% CI {tO['ols_ci_lo']:+.2f} to {tO['ols_ci_hi']:+.2f}, p={tO['ols_p']:.2f}) over {len(full)} complete weeks, and monthly OTIF moved only from {mon.OTIF.iloc[0]*100:.1f}% (Mar) to {mon.OTIF.iloc[-1]*100:.1f}% (Aug) against a {tg['OTIF']*100:.1f}% target. On trend the target is not reachable: even the upper CI slope ({tO['ols_ci_hi']:+.2f}pp/week) would need about {tO['weeks_to_target_at_slope_upper']:.0f} weeks, and the 12-week forecast is {mid[-1]*100:.1f}% (95% range {lo[-1]*100:.1f}-{hi[-1]*100:.1f}%; 4-week holdout MAE {val['linear_trend']['MAE_pp']:.1f}pp, MAPE {val['linear_trend']['MAPE_pct']:.1f}%). Escalate the recovery plan; no target date can be promised on current evidence.",
 key_numbers=[kn('Weekly OTIF slope (OLS, HC3)',tO['ols_slope_pp_wk'],'pp/week'),kn('Slope 95% CI low',tO['ols_ci_lo'],'pp/week'),kn('Slope 95% CI high',tO['ols_ci_hi'],'pp/week'),kn('Slope p-value',tO['ols_p'],'p'),
   kn('Order-level slope (LPM, cluster by account)',tO['lpm_slope_pp_wk'],'pp/week'),kn('Order-level slope p',tO['lpm_p'],'p'),
   kn('OT weekly slope',tr['OT']['ols_slope_pp_wk'],'pp/week'),kn('OT slope p',tr['OT']['ols_p'],'p'),kn('IF weekly slope',tr['IF']['ols_slope_pp_wk'],'pp/week'),kn('IF slope p',tr['IF']['ols_p'],'p'),
   kn('Complete weeks used',len(full),'weeks'),kn('Partial weeks excluded',int((~wk.complete).sum()),'weeks'),kn('OTIF target',tg['OTIF']*100,'%'),kn('Latest 4-week OTIF',tO['latest']*100,'%'),
   kn('Holdout MAE, linear trend',val['linear_trend']['MAE_pp'],'pp','last 4 complete weeks'),kn('Holdout MAPE, linear trend',val['linear_trend']['MAPE_pct'],'%','last 4 complete weeks'),
   kn('Holdout MAE, mean model',val['mean']['MAE_pp'],'pp','last 4 complete weeks'),kn('Holdout MAPE, mean model',val['mean']['MAPE_pct'],'%','last 4 complete weeks'),
   kn('Forecast OTIF +12 weeks',mid[-1]*100,'%','forecast'),kn('Forecast 95% low',lo[-1]*100,'%','forecast'),kn('Forecast 95% high',hi[-1]*100,'%','forecast'),kn('Probability forecast path reaches target within 12 weeks',reach_prob*100,'%','forecast'),kn('Weeks outside 3-sigma p-chart limits',int(full.ooc.sum()),f'of {len(full)} weeks')],
 method="Monthly and weekly (Mon-Sun, by placement date) OT/IF/OTIF vs order-weighted targets. Partial weeks (fewer than 7 placement days: first and last) are reported but excluded from the trend and forecast. Trend: OLS on complete-week rates with HC3 errors, cross-checked with an order-level linear probability model (account-clustered SE) and logistic slope. Forecast: mean, naive, linear-trend and damped-Holt compared on a 4-week holdout (MAE/MAPE) and by rolling-origin MAE; linear-trend 12-week range (the mean model has a slightly lower rolling-origin MAE, so the models are practically equivalent; linear is kept because it carries slope uncertainty) by residual bootstrap (2000, seed 42, includes parameter and noise uncertainty). A p-chart (3-sigma) screens anomalous weeks.",
 assumptions=["Week = Monday-Sunday of order placement date","Target held constant at the order-weighted mean over the period","Residuals roughly exchangeable across weeks (Durbin-Watson reported in tables)"],
 caveats=["Only about 25 complete weeks and 6 months: no seasonality can be estimated or claimed","Forecast assumes the process continues unchanged; a recovery programme would break that assumption","Placement-date basis, not delivery-date basis"],
 confidence={'level':'high','reason':'Flat trend is consistent across OT, IF and OTIF and across weekly and order-level estimators; forecast error is small relative to the target gap'},
 decision_implication="Do not hold the plan: trend gives no route to target, so escalate. Promise customers and the board no date; report weekly progress against the interim milestones set in the recovery plan.",
 tables={'monthly':mon.assign(month=mon.month.astype(str)).round(4).to_dict('records'),'weekly':w1.round(4).to_dict('records'),'trend':tr,'holdout_validation':val,'forecast_12w':{'low':lo,'mid':mid,'high':hi}})
