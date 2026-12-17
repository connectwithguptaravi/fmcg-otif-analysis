import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from common import _c
import statsmodels.api as sm, statsmodels.formula.api as smf
o, l, c, p, t, d = load()
od = l.groupby('order_id').agg(agreed=('agreed_delivery_date','first'), actual=('actual_delivery_date','first')).reset_index()
o = o.merge(od, on='order_id')
# daily table over all 183 placement days
alldays = pd.DataFrame({'date': pd.date_range('2022-03-01','2022-08-30')})
dd = o.groupby('order_placement_date').agg(orders=('otif','size'), units=('order_qty','sum'), lines=('n_lines','sum'), OT=('on_time','mean'), IF=('in_full','mean'), OTIF=('otif','mean')).reset_index().rename(columns={'order_placement_date':'date'})
dd = alldays.merge(dd, on='date', how='left'); assert dd.orders.notna().all() and len(dd)==183
dd['weekday'] = dd.date.dt.day_name()
# workload on the agreed delivery date (dispatch day): orders due that day
due = o.groupby('agreed').agg(due_orders=('otif','size'), due_OT=('on_time','mean'), due_OTIF=('otif','mean')).reset_index().rename(columns={'agreed':'date'})
dd = dd.merge(due, on='date', how='left')
def corr(x, y):
    r = stats.pearsonr(x, y); s = stats.spearmanr(x, y)
    z = np.arctanh(r.statistic); se = 1/np.sqrt(len(x)-3); ci = np.tanh([z-1.96*se, z+1.96*se])
    return dict(pearson=r.statistic, p=r.pvalue, ci_lo=ci[0], ci_hi=ci[1], spearman=s.statistic, spearman_p=s.pvalue, n=len(x))
res = {}
for volname in ['orders','units']:
    for m in ['OT','IF','OTIF']: res[f'{volname}_vs_{m}'] = corr(dd[volname], dd[m])
# sensitivity: drop the two truncated end days (Aug 29-30, low volume likely cut-off)
d2 = dd[dd.date<'2022-08-29']
sens = {m: corr(d2.orders, d2[m]) for m in ['OT','IF','OTIF']}
# due-day workload (only days with due data, with full coverage 2022-03-02..2022-08-30ish)
dz = dd.dropna(subset=['due_orders']); dz = dz[(dz.date>='2022-03-04')&(dz.date<='2022-08-26')]
due_res = {m: corr(dz.due_orders, dz[{'OT':'due_OT','OTIF':'due_OTIF'}[m]]) for m in ['OT','OTIF']}
# volume nature: weekly volume range, relative to mean; is volume variation just binomial noise? (dispersion)
disp = dd.orders.var()/dd.orders.mean()
# partial correlation controlling weekday (residualise)
def resid(v): return smf.ols(f'{v} ~ C(weekday)', dd).fit().resid
pc = {m: stats.pearsonr(resid('orders'), resid(m)) for m in ['OT','IF','OTIF']}
# order-level logit: OT ~ daily volume (standardised) with customer FE, clustered by date
o = o.merge(dd[['date','orders']].rename(columns={'date':'order_placement_date','orders':'day_orders'}), on='order_placement_date')
o['vol_z'] = (o.day_orders-dd.orders.mean())/dd.orders.std(); o['cust']=o.customer_id.astype(str)
lg = {}
for m,f in [('OT','on_time'),('IF','in_full'),('OTIF','otif')]:
    mm = smf.logit(f'{f} ~ vol_z + C(cust)', o).fit(disp=0, cov_type='cluster', cov_kwds={'groups': o.order_placement_date.astype(str)})
    lg[m] = dict(OR_per_sd=np.exp(mm.params['vol_z']), lo=np.exp(mm.conf_int().loc['vol_z',0]), hi=np.exp(mm.conf_int().loc['vol_z',1]), p=mm.pvalues['vol_z'])
# high-volume days (top decile) vs rest
thr = dd.orders.quantile(0.9); hi_ = dd[dd.orders>=thr]; lo_ = dd[dd.orders<thr]
hv = {m: dict(hi=hi_[m].mean(), rest=lo_[m].mean(), mw_p=stats.mannwhitneyu(hi_[m], lo_[m]).pvalue) for m in ['OT','IF','OTIF']}
# weekday: Kruskal on daily rates + order-level chi-square + clustered logit joint test (placement weekday)
wdays = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
wd = {}
for m,f in [('OT','on_time'),('IF','in_full'),('OTIF','otif')]:
    kw = stats.kruskal(*[dd[dd.weekday==w][m] for w in wdays]); ch = stats.chi2_contingency(pd.crosstab(o.weekday, o[f]))
    wd[m] = dict(kruskal_p=kw.pvalue, chi2_p=ch[1], range_pp=(o.groupby('weekday')[f].mean().max()-o.groupby('weekday')[f].mean().min())*100)
wvol = dd.groupby('weekday').orders.mean().reindex(wdays)
kv = stats.kruskal(*[dd[dd.weekday==w].orders for w in wdays])
# anomaly lens: robust z of daily volume and OTIF, flag |z|>3.5 (MAD)
def rz(x): med = x.median(); mad = (x-med).abs().median()*1.4826; return (x-med)/mad
dd['z_orders'] = rz(dd.orders); dd['z_OTIF'] = rz(dd.OTIF)
anom = dd[(dd.z_orders.abs()>3.5)|(dd.z_OTIF.abs()>3.5)][['date','orders','OTIF','z_orders','z_OTIF']]
anom['date'] = anom.date.astype(str)
print(pd.DataFrame(res).T.round(3)); print(pd.DataFrame(sens).T.round(3)); print(due_res); print(lg); print(hv); print(wd); print(kv.pvalue); print(anom)
r_ot = res['orders_vs_OT']; r_if = res['orders_vs_IF']; r_o = res['orders_vs_OTIF']
write('q09',
 answer=f"Daily volume ranges {int(dd.orders.min())}-{int(dd.orders.max())} orders (mean {dd.orders.mean():.0f}) across 183 days. Higher volume days are associated with lower on-time (r={r_ot['pearson']:.2f}, 95% CI {r_ot['ci_lo']:.2f} to {r_ot['ci_hi']:.2f}, p={r_ot['p']:.1e}) but not with in-full (r={r_if['pearson']:.2f}, p={r_if['p']:.2f}) or OTIF (r={r_o['pearson']:.2f}, p={r_o['p']:.2f}); the OT link is {'robust' if sens['OT']['p']<0.05 else 'not robust'} to dropping the two truncated final days (r={sens['OT']['pearson']:.2f}). The effect is small: on the busiest 10% of days OT is {hv['OT']['hi']*100:.1f}% vs {hv['OT']['rest']*100:.1f}% otherwise (Mann-Whitney p={hv['OT']['mw_p']:.1g}; OR {lg['OT']['OR_per_sd']:.2f} per +1 SD volume, CI {lg['OT']['lo']:.2f}-{lg['OT']['hi']:.2f}) and it does not carry through to OTIF. Weekday differences are small (OTIF range {wd['OTIF']['range_pp']:.1f}pp, Kruskal p={wd['OTIF']['kruskal_p']:.2f}) and not significant. Recommendation: do not fund peak-day capacity on this evidence; a modest on-time sensitivity to volume justifies monitoring and a dispatch-slot pilot at most. Capacity is not observed directly.",
 key_numbers=[kn('Days computed',len(dd),'days'),kn('Daily orders min',dd.orders.min(),'orders'),kn('Daily orders mean',dd.orders.mean(),'orders'),kn('Daily orders max',dd.orders.max(),'orders'),
   kn('Pearson r volume vs OT',r_ot['pearson'],'r'),kn('p volume vs OT',r_ot['p'],'p'),kn('Spearman rho volume vs OT',r_ot['spearman'],'rho'),kn('Pearson r volume vs IF',r_if['pearson'],'r'),kn('p volume vs IF',r_if['p'],'p'),kn('Pearson r volume vs OTIF',r_o['pearson'],'r'),kn('p volume vs OTIF',r_o['p'],'p'),
   kn('r volume vs OT excl. last 2 days',sens['OT']['pearson'],'r'),kn('p excl. last 2 days',sens['OT']['p'],'p'),kn('OT odds ratio per +1 SD daily volume (account FE, day-clustered)',lg['OT']['OR_per_sd'],'odds ratio'),kn('OR CI low',lg['OT']['lo'],'odds ratio'),kn('OR CI high',lg['OT']['hi'],'odds ratio'),
   kn('OT on top-decile volume days',hv['OT']['hi']*100,'%'),kn('OT on other days',hv['OT']['rest']*100,'%'),kn('Weekday Kruskal p, OTIF',wd['OTIF']['kruskal_p'],'p'),kn('Weekday Kruskal p, OT',wd['OT']['kruskal_p'],'p'),kn('Weekday Kruskal p, IF',wd['IF']['kruskal_p'],'p'),kn('Weekday Kruskal p, daily volume',kv.pvalue,'p')],
 method="Daily series over all 183 placement days (orders, units, OT/IF/OTIF rates). Pearson (Fisher-z CI) and Spearman correlations of daily order volume with each metric; sensitivity excluding the truncated last two days; partial correlations net of weekday; order-level logit with account fixed effects and day-clustered SE (OR per SD of daily volume); top-decile vs other days (Mann-Whitney); weekday differences by Kruskal-Wallis on daily rates and chi-square on orders; MAD-based robust-z screen for anomalous days. Volume on agreed delivery date is checked as a closer proxy of dispatch load.",
 assumptions=["Daily orders placed is the available proxy for workload; dispatch load falls on the delivery date, which is 1-3 days later","Daily rates treated as independent across days (autocorrelation not modelled; Spearman and clustered logit as cross-checks)"],
 caveats=["Capacity (trucks, labour, slots) is not observed, so a volume link is only a hint","Aug 29-30 are low-volume days at the edge of the extract; handled by sensitivity","Correlation is not causal; volume and OT could both follow a common factor such as chain mix"],
 confidence={'level':'medium','reason':'Full 183-day series with clear p-values, but only a proxy for capacity'},
 decision_implication="No case yet for peak-day capacity funding; ask the warehouse for dispatch-slot and truck counts on the 10 busiest days to test the on-time sensitivity directly before spending.",
 tables={'daily':dd.assign(date=dd.date.astype(str)).round(4).to_dict('records'),'correlations':res,'sensitivity_excl_last2':sens,'due_day_correlations':due_res,'partial_corr_weekday_adj':{k:{'r':v.statistic,'p':v.pvalue} for k,v in pc.items()},'order_level_logit':lg,'weekday':wd,'weekday_mean_volume':wvol.to_dict(),'anomalous_days':anom.to_dict('records')})
