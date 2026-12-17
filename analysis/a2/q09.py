import sys, os, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')
from common import *
import statsmodels.formula.api as smf
o, l, c, p, t, d = load()
M=['on_time','in_full','otif']
day = o.groupby('order_placement_date').agg(orders=('otif','size'), units=('order_qty','sum'), **{m:(m,'mean') for m in M})
day = day.reindex(d.date).fillna(0); assert len(day)==183 and (day.orders>0).all()
day['lines']=l.groupby('order_placement_date').size().reindex(d.date).values
day['weekday']=day.index.day_name()
vol = {}
for m in M:
    for v in ['orders','lines','units']:
        pr=stats.pearsonr(day[v], day[m]); sp=stats.spearmanr(day[v], day[m])
        # Fisher-z CI for Pearson
        z=np.arctanh(pr.statistic); se=1/np.sqrt(len(day)-3); ci=(np.tanh(z-1.96*se), np.tanh(z+1.96*se))
        vol[f'{m}~{v}']=dict(pearson=pr.statistic, p=pr.pvalue, ci_lo=ci[0], ci_hi=ci[1], spearman=sp.statistic, spearman_p=sp.pvalue)
# order-level: account-FE logistic with daily order count (cluster by account) and quartile contrast
o2=o.merge(day[['orders']].rename(columns={'orders':'day_orders'}), left_on='order_placement_date', right_index=True)
o2['dv']=(o2.day_orders-day.orders.mean())/day.orders.std()
lg={}
for m in M:
    r=smf.logit(f'{m} ~ dv + C(customer_id)', data=o2).fit(disp=0, cov_type='cluster', cov_kwds={'groups':o2.customer_id})
    lg[m]=dict(OR_per_SD=float(np.exp(r.params['dv'])), lo=float(np.exp(r.conf_int().loc['dv',0])), hi=float(np.exp(r.conf_int().loc['dv',1])), p=float(r.pvalues['dv']))
# high-volume days (top decile) vs rest
thr=day.orders.quantile(.9); hv=day[day.orders>=thr]; rest=day[day.orders<thr]
hvcmp={m:dict(top_decile=float(np.average(hv[m],weights=hv.orders)), rest=float(np.average(rest[m],weights=rest.orders)), mw_p=float(stats.mannwhitneyu(hv[m],rest[m]).pvalue)) for m in M}
# weekday tests on order-level (chi-square) and on daily rates (Kruskal)
wd={}
for m in M:
    tab=pd.crosstab(o.order_placement_date.dt.day_name(), o[m]); chi,pv,dof,_=stats.chi2_contingency(tab)
    kw=stats.kruskal(*[x[m].values for _,x in day.groupby('weekday')])
    wd[m]=dict(chi2_p=pv, chi2=chi, V=float(np.sqrt(chi/(len(o)*1))), kw_p=kw.pvalue)
wdt=day.groupby('weekday').agg(days=('orders','size'), mean_orders=('orders','mean'), otif=('otif','mean'), ot=('on_time','mean'), inf=('in_full','mean')).reindex(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
wdt['otif_order_weighted']=o.groupby(o.order_placement_date.dt.day_name())['otif'].mean().reindex(wdt.index)
# volume across weekdays
kwv=stats.kruskal(*[x.orders.values for _,x in day.groupby('weekday')])
print(day.orders.describe()); print({k:(round(v['pearson'],3),round(v['p'],3)) for k,v in vol.items()}); print(lg); print(wd); print(wdt.round(4)); print(kwv)
# sensitivity: drop the two truncated end days (29-30 Aug: 118 and 63 orders vs mean ~173) and fit slope in pp per +10 orders/day
core = day[day.orders>=150]
sens={}
for m in M:
    pr=stats.pearsonr(core.orders, core[m]); sp=stats.spearmanr(core.orders, core[m])
    X=np.column_stack([np.ones(len(core)), core.orders]); b=np.linalg.lstsq(X, core[m].values, rcond=None)[0]
    resid=core[m].values-X@b; s2=resid@resid/(len(core)-2); se=np.sqrt(s2*np.linalg.inv(X.T@X)[1,1])
    sens[m]=dict(n_days=len(core), pearson=pr.statistic, p=pr.pvalue, spearman=sp.statistic, spearman_p=sp.pvalue, slope_pp_per_10_orders=b[1]*10*100, slope_lo=(b[1]-1.96*se)*10*100, slope_hi=(b[1]+1.96*se)*10*100)
o3=o2[o2.day_orders>=150]; lgs={}
for m in M:
    r=smf.logit(f'{m} ~ dv + C(customer_id)', data=o3).fit(disp=0, cov_type='cluster', cov_kwds={'groups':o3.customer_id})
    lgs[m]=dict(OR_per_SD=float(np.exp(r.params['dv'])), lo=float(np.exp(r.conf_int().loc['dv',0])), hi=float(np.exp(r.conf_int().loc['dv',1])), p=float(r.pvalues['dv']))
print(sens, lgs)

# --- REWORK: due-day load test. Outcome aligned to the DUE date: orders due that day vs OT/IF/OTIF of those same orders.
due = l.groupby('order_id').agg(due=('agreed_delivery_date','first'), nd=('agreed_delivery_date','nunique'))
assert due.nd.max()==1
od = o.merge(due[['due']], left_on='order_id', right_index=True)
dd = od.groupby('due').agg(orders_due=('otif','size'), **{m:(m,'mean') for m in M})
dd['weekday']=dd.index.day_name()
n_due_all = len(dd)
# first two due days (2-3 Mar) only get orders placed on 1-2 Mar (window start), so they are truncated, mirroring 29-30 Aug on the placement side
ddc = dd[dd.orders_due>=150]
due_res={}
for m in M:
    pr=stats.pearsonr(ddc.orders_due, ddc[m]); sp=stats.spearmanr(ddc.orders_due, ddc[m])
    X=np.column_stack([np.ones(len(ddc)), ddc.orders_due]); b=np.linalg.lstsq(X, ddc[m].values, rcond=None)[0]
    resid=ddc[m].values-X@b; s2=resid@resid/(len(ddc)-2); se=np.sqrt(s2*np.linalg.inv(X.T@X)[1,1])
    # partial correlation net of weekday
    Wd=pd.get_dummies(ddc.weekday, drop_first=True).astype(float); Z=np.column_stack([np.ones(len(ddc)), Wd.values])
    rx=ddc.orders_due.values-Z@np.linalg.lstsq(Z, ddc.orders_due.values, rcond=None)[0]; ry=ddc[m].values-Z@np.linalg.lstsq(Z, ddc[m].values, rcond=None)[0]
    pc=stats.pearsonr(rx, ry)
    due_res[m]=dict(n_days=len(ddc), pearson=pr.statistic, p=pr.pvalue, spearman=sp.statistic, spearman_p=sp.pvalue, slope_pp_per_10_orders=b[1]*10*100, slope_lo=(b[1]-1.96*se)*10*100, slope_hi=(b[1]+1.96*se)*10*100, partial_weekday_r=pc.statistic, partial_weekday_p=pc.pvalue)
hold = holm([due_res[m]['p'] for m in M])
for m,pp in zip(M,hold): due_res[m]['p_holm']=pp
# also Holm across the 3 placement-day (181-day) tests
core_p={}
for m in M:
    for v in ['orders','lines','units']:
        core_p[(m,v)]=stats.pearsonr(core[v], core[m]).pvalue
hp = dict(zip(core_p.keys(), holm(list(core_p.values()))))
for m in M: sens[m]['p_holm']=float(hp[(m,'orders')])
core9_holm = {f'{m}~{v}':float(hp[(m,v)]) for (m,v) in hp}
od2 = od.merge(ddc[['orders_due']], left_on='due', right_index=True)
od2['dv']=(od2.orders_due-ddc.orders_due.mean())/ddc.orders_due.std()
lgd={}
for m in M:
    r=smf.logit(f'{m} ~ dv + C(customer_id)', data=od2).fit(disp=0, cov_type='cluster', cov_kwds={'groups':od2.customer_id})
    lgd[m]=dict(OR_per_SD=float(np.exp(r.params['dv'])), lo=float(np.exp(r.conf_int().loc['dv',0])), hi=float(np.exp(r.conf_int().loc['dv',1])), p=float(r.pvalue if False else r.pvalues['dv']))
thr_d=ddc.orders_due.quantile(.9); hvd=ddc[ddc.orders_due>=thr_d]; rd=ddc[ddc.orders_due<thr_d]
hv_due={m:dict(top_decile=float(np.average(hvd[m],weights=hvd.orders_due)), rest=float(np.average(rd[m],weights=rd.orders_due)), mw_p=float(stats.mannwhitneyu(hvd[m],rd[m]).pvalue)) for m in M}
print(due_res, lgd, hv_due)
# BH over 9 pearson tests
ks=list(vol); pb=bh([vol[k]['p'] for k in ks])
for k,pp in zip(ks,pb): vol[k]['p_bh']=pp
anysig = any(vol[k]['p_bh']<0.05 for k in ks) or any(wd[m]['chi2_p']<0.05 for m in M)
r_o=vol['otif~orders']
save('q09',

 answer=(f"Yes for lateness only, not for OTIF. Headline on the {sens['on_time']['n_days']} full placement days (the last two days, 29-30 Aug, are truncated by the extract window: 118 and 63 orders vs about 173): on-time falls on busier days (OT r={sens['on_time']['pearson']:+.2f}, {sens['on_time']['slope_pp_per_10_orders']:+.1f}pp OT per +10 orders/day, 95% CI {sens['on_time']['slope_lo']:+.1f} to {sens['on_time']['slope_hi']:+.1f}; account-FE odds ratio {lgs['on_time']['OR_per_SD']:.2f} per +1 SD, p={lgs['on_time']['p']:.2g}); the all-183-day figure (r={vol['on_time~orders']['pearson']:+.2f}) is diluted by those two days and is not quoted as the result. The same test on the DUE date, which is the day dispatch must deliver, gives the same answer: across {due_res['on_time']['n_days']} full due days (due days 2-3 Mar excluded as truncated), orders due vs on-time of those orders r={due_res['on_time']['pearson']:+.2f} (p={due_res['on_time']['p']:.1g}, Holm p={due_res['on_time']['p_holm']:.1g}), {due_res['on_time']['slope_pp_per_10_orders']:+.1f}pp OT per +10 orders due ({due_res['on_time']['slope_lo']:+.1f} to {due_res['on_time']['slope_hi']:+.1f}), still r={due_res['on_time']['partial_weekday_r']:+.2f} net of weekday; the top-decile heaviest due days run OT {hv_due['on_time']['top_decile']*100:.1f}% vs {hv_due['on_time']['rest']*100:.1f}%. "
         f"IF moves the other way on placement days (r={sens['in_full']['pearson']:+.2f}, raw p={sens['in_full']['p']:.3f}, Holm-adjusted p={sens['in_full']['p_holm']:.3f} across the 9 volume tests on these days, {'significant' if sens['in_full']['p_holm']<0.05 else 'not significant'} after correction, and the effect is small at {sens['in_full']['slope_pp_per_10_orders']:+.1f}pp per +10 orders/day) and OTIF is flat (r={sens['otif']['pearson']:+.2f}, p={sens['otif']['p']:.2f}; due-day r={due_res['otif']['pearson']:+.2f}, p={due_res['otif']['p']:.2f}). Weekday differences are not significant (order-level chi-square p: OTIF {wd['otif']['chi2_p']:.2f}, OT {wd['on_time']['chi2_p']:.2f}, IF {wd['in_full']['chi2_p']:.2f}). "
         f"The load link to lateness is real but small next to the {(o.otif_target.mean()-o.otif.mean())*100:.0f}pp OTIF gap and does not reach OTIF. Capacity itself is not observed: ask the warehouse for slot and truck counts on the 10 busiest due days before funding anything."),
 key_numbers=[kn('Placement days in headline test (excl. 29-30 Aug)',sens['on_time']['n_days'],'days'),kn('Due days in due-day test',due_res['on_time']['n_days'],'days'),kn('Due-day Pearson r, OT vs orders due',due_res['on_time']['pearson'],'r'),kn('Due-day OT slope per +10 orders due',due_res['on_time']['slope_pp_per_10_orders'],'pp'),kn('Due-day OT slope 95% CI',[due_res['on_time']['slope_lo'],due_res['on_time']['slope_hi']],'pp'),kn('Due-day OT r net of weekday',due_res['on_time']['partial_weekday_r'],'r'),kn('Due-day OTIF r',due_res['otif']['pearson'],'r'),kn('Due-day OT account-FE OR per +1 SD',lgd['on_time']['OR_per_SD'],'odds ratio'),kn('Placement-day (181 d) OT Pearson r',sens['on_time']['pearson'],'r'),kn('Placement-day (181 d) IF Holm p',sens['in_full']['p_holm'],'p'),kn('Days in all-day tests',len(day),'days'),kn('Mean orders per day',day.orders.mean(),'orders'),kn('Daily orders min/max',[int(day.orders.min()),int(day.orders.max())],'orders'),kn('Pearson r OTIF vs daily orders',r_o['pearson'],'r'),kn('p',r_o['p'],'p'),kn('Pearson r OT vs orders',vol['on_time~orders']['pearson'],'r'),kn('p OT',vol['on_time~orders']['p'],'p'),kn('Pearson r IF vs orders',vol['in_full~orders']['pearson'],'r'),kn('p IF',vol['in_full~orders']['p'],'p'),
   kn('Account-FE logit OR per +1 SD daily orders (OTIF)',lg['otif']['OR_per_SD'],'odds ratio'),kn('OR 95% CI',[lg['otif']['lo'],lg['otif']['hi']],'odds ratio'),kn('OT slope excl. truncated days',sens['on_time']['slope_pp_per_10_orders'],'pp OT per +10 orders/day'),kn('OT slope 95% CI',[sens['on_time']['slope_lo'],sens['on_time']['slope_hi']],'pp per +10 orders/day'),kn('OT Spearman excl truncated days',sens['on_time']['spearman'],'rho'),kn('Account-FE OR per +1 SD daily orders (OT)',lg['on_time']['OR_per_SD'],'odds ratio'),kn('Weekday chi-square p (OTIF)',wd['otif']['chi2_p'],'p'),kn('Weekday chi-square p (OT)',wd['on_time']['chi2_p'],'p'),kn('Weekday chi-square p (IF)',wd['in_full']['chi2_p'],'p'),kn('Top-decile volume days OTIF',hvcmp['otif']['top_decile'],'fraction')],
 method="Daily order, line and unit counts by order-placement date for all 183 days; daily OT/IF/OTIF rates; headline tests exclude the two truncated end days (29-30 Aug) and are repeated on the due date (orders due per day vs OT/IF/OTIF of those orders, days with <150 orders due excluded), with Holm over the 9 volume tests (placement days) and over 3 outcomes (due days), weekday-partial correlation and account-FE logit; Pearson (Fisher-z CI) and Spearman correlations of rate vs volume with BH correction over the 9 tests; account-fixed-effect logit with daily volume (SD units), clustered SEs; top-decile vs rest (Mann-Whitney); weekday differences by order-level chi-square (Cramer's V) and Kruskal-Wallis on daily rates.",
 assumptions=["Two views: placement day (all 183 and the 181-day headline) and due day (outcome aligned to the agreed delivery date)","Daily volume is a proxy for load on dispatch/warehouse"],
 caveats=["Capacity is not observed (no warehouse, fleet or stock data); a null correlation does not prove capacity is adequate, only that volume variation here does not move service","Narrow daily volume range (see min/max) limits ability to detect a threshold effect","Weekday of placement differs from dispatch weekday (due-day test addresses this)","Due-day tests drop 2-3 Mar, which only contain orders placed on 1-2 Mar"],
 confidence={'level':'medium','reason':'181 full days (183 shown for reference) and due-day alignment; OT-volume link consistent across Pearson, Spearman and account-FE logit with and without end days, but it is correlational, capacity is unobserved and volume range is narrow.'},
 decision_implication="Do not fund broad peak-day capacity or change lead-time policy on weekday grounds; pilot targeted dispatch capacity on the busiest due days for on-time only, after the warehouse supplies slot and truck counts, and direct the main spend at the network-wide on-time and fill problems (Q03).",
 rework_notes='Headline moved to the 181 full days (r about -0.46) with reason (29-30 Aug truncated); added due-day load test (orders due per day vs OT of those orders) with weekday partial, FE logit, top-decile and Holm; IF-volume link reported with its Holm-adjusted p across 9 tests; capacity pilot conditioned on warehouse slot/truck data.',
 tables={'due_day_tests':due_res,'placement_181d_holm_9_tests':core9_holm,'due_day_account_fe_logit':lgd,'due_day_top_decile':hv_due,'daily':day.reset_index().assign(date=lambda x: x['date'].astype(str)).round(4).to_dict('records'),'correlations':vol,'account_fe_logit':lg,'sensitivity_excl_truncated_days':sens,'account_fe_logit_excl_truncated':lgs,'weekday_tests':wd,'weekday_table':wdt.reset_index().round(4).to_dict('records'),'top_decile_vs_rest':hvcmp,'weekday_volume_KW_p':kwv.pvalue})
