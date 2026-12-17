import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from common import _c
import statsmodels.formula.api as smf
o, l, c, p, t, d = load()
l['category'] = l.category.str.title()
mix = l.assign(dairy=(l.category=='Dairy')*1, food=(l.category=='Food')*1, bev=(l.category=='Beverages')*1).groupby('order_id')[['dairy','food','bev']].max()
o = o.join(mix, on='order_id')
o['log_qty'] = np.log(o.order_qty); o['multi'] = (o.n_lines>1)*1
rng = np.random.default_rng(42)
# city vs target with account-cluster bootstrap CI
cities = ['Surat','Ahmedabad','Vadodara']
acc = o.groupby(['city','customer_id']).agg(n=('otif','size'), ot=('on_time','sum'), if_=('in_full','sum'), otif=('otif','sum'), ot_t=('ot_target','mean'), if_t=('if_target','mean'), otif_t=('otif_target','mean')).reset_index()
rows = []
for city in cities:
    a = acc[acc.city==city]; n = a.n.sum(); r = {'city':city,'orders':int(n),'accounts':len(a)}
    for m,f in [('ot','ot'),('if','if_'),('otif','otif')]:
        k = a[f].sum(); pr = k/n; lo, hi = wilson(k, n); tg = (o[o.city==city][{'ot':'ot_target','if':'if_target','otif':'otif_target'}[m]]).mean()
        bs = []
        for _ in range(2000):
            s = a.sample(len(a), replace=True, random_state=int(rng.integers(1e9))); bs.append(s[f].sum()/s.n.sum())
        r.update({m:pr, f'{m}_wilson_lo':lo, f'{m}_wilson_hi':hi, f'{m}_clusterboot_lo':np.percentile(bs,2.5), f'{m}_clusterboot_hi':np.percentile(bs,97.5), f'{m}_target':tg, f'{m}_gap_pp':(pr-tg)*100})
    rows.append(r)
cty = pd.DataFrame(rows)
# unadjusted test
chi = stats.chi2_contingency(pd.crosstab(o.city, o.otif))
chi_ot = stats.chi2_contingency(pd.crosstab(o.city, o.on_time))[1]; chi_if = stats.chi2_contingency(pd.crosstab(o.city, o.in_full))[1]
# collinearity: chain-city
ct = pd.crosstab(o.chain, o.city)>0
cc = pd.get_dummies(o[['chain','city']], drop_first=True).astype(float)
cond = np.linalg.cond(np.column_stack([np.ones(len(cc)), cc.values]))
# mix-adjusted logistic with chain FE (customer FE would be perfectly collinear with city), cluster SE by customer
base = "n_lines + log_qty + lead_time_days + dairy + food + C(weekday)"
res = {}
for m in ['otif','on_time','in_full']:
    mod = smf.logit(f"{m} ~ C(city, Treatment('Surat')) + C(chain) + {base}", o).fit(disp=0, cov_type='cluster', cov_kwds={'groups': o.customer_id})
    out = {}
    for city in ['Ahmedabad','Vadodara']:
        nm = f"C(city, Treatment('Surat'))[T.{city}]"
        b, se = mod.params[nm], mod.bse[nm]; out[city] = dict(OR=np.exp(b), lo=np.exp(b-1.96*se), hi=np.exp(b+1.96*se), p=mod.pvalues[nm])
    # AME in pp
    ame = mod.get_margeff(at='overall').summary_frame() if False else None
    # joint LR test of city (unclustered) and Wald (clustered)
    mred = smf.logit(f"{m} ~ C(chain) + {base}", o).fit(disp=0)
    lr = 2*(mod.llf-mred.llf); out['LR_city_p'] = stats.chi2.sf(lr, 2); out['n'] = int(mod.nobs)
    wt = mod.wald_test([f"C(city, Treatment('Surat'))[T.{cc_}] = 0" for cc_ in ['Ahmedabad','Vadodara']], scalar=True, use_f=False)
    out['Wald_cluster_city_p'] = float(wt.pvalue)
    res[m] = out
    # average marginal effect of city on prob (pp) via prediction
    pr = {}
    for city in cities:
        dd = o.copy(); dd['city'] = city; pr[city] = mod.predict(dd).mean()
    out['adj_rate'] = pr
# crude vs adjusted
print('cond', cond)
# without chain FE (city only): crude OR
mod0 = smf.logit("otif ~ C(city, Treatment('Surat'))", o).fit(disp=0, cov_type='cluster', cov_kwds={'groups': o.customer_id})
# gate sizing: n for +/-3pp half-width at p=0.3 and p=0.65
n_ci3 = int(np.ceil(1.96**2*0.5*0.5/0.03**2))
net_gap = (o.otif.mean()-o.otif_target.mean())*100
worst = cty.sort_values('otif').iloc[0]; best = cty.sort_values('otif').iloc[-1]
ra = res['otif']; rot = res['on_time']; rif = res['in_full']
print({k: (v['LR_city_p'], v['Wald_cluster_city_p']) for k, v in res.items()})
write('q05',
 answer=f"City differences are small: OTIF is Surat {cty.set_index('city').loc['Surat','otif']*100:.1f}%, Ahmedabad {cty.set_index('city').loc['Ahmedabad','otif']*100:.1f}%, Vadodara {cty.set_index('city').loc['Vadodara','otif']*100:.1f}% and all three sit about {abs(net_gap):.0f}pp below their targets. After controlling chain, lines per order, order size, lead time, category mix and weekday, Vadodara's odds of OTIF are {ra['Vadodara']['OR']:.2f}x Surat's (95% CI {ra['Vadodara']['lo']:.2f}-{ra['Vadodara']['hi']:.2f}, p={ra['Vadodara']['p']:.3f}) and Ahmedabad's {ra['Ahmedabad']['OR']:.2f}x (CI {ra['Ahmedabad']['lo']:.2f}-{ra['Ahmedabad']['hi']:.2f}, p={ra['Ahmedabad']['p']:.3f}); the CIs span 1, so there is no reliable city effect once chain mix and account clustering are allowed for. The cluster-robust joint Wald test for city gives p={ra['Wald_cluster_city_p']:.2f}; the unclustered likelihood-ratio test gives p={ra['LR_city_p']:.4f}, which is anti-conservative because it treats {len(o):,} orders as independent when they come from 35 accounts (11-12 per city) and so ignores account-level correlation; it is reported for transparency only, and the Wald p is the one to use. Adjusted OT and IF show the same: on-time Vadodara OR {rot['Vadodara']['OR']:.2f} ({rot['Vadodara']['lo']:.2f}-{rot['Vadodara']['hi']:.2f}), Ahmedabad {rot['Ahmedabad']['OR']:.2f} ({rot['Ahmedabad']['lo']:.2f}-{rot['Ahmedabad']['hi']:.2f}), joint Wald p={rot['Wald_cluster_city_p']:.2f}; in-full Vadodara OR {rif['Vadodara']['OR']:.2f} ({rif['Vadodara']['lo']:.2f}-{rif['Vadodara']['hi']:.2f}), Ahmedabad {rif['Ahmedabad']['OR']:.2f} ({rif['Ahmedabad']['lo']:.2f}-{rif['Ahmedabad']['hi']:.2f}), joint Wald p={rif['Wald_cluster_city_p']:.2f} (all vs Surat). The crude chi-square p={chi[1]:.4f} mostly reflects chain mix. The network-wide shortfall, not the city, is the issue. Recommendation: HOLD expansion until the gate below is met; opening a fourth city now would replicate a ~{abs(net_gap):.0f}pp target gap.",
 key_numbers=[kn(f'{r.city} OTIF',r.otif*100,'%') for r in cty.itertuples()]+[kn(f'{r.city} OTIF gap vs target',r.otif_gap_pp,'pp') for r in cty.itertuples()]+
  [kn(f'{r.city} OTIF Wilson CI',f"{r.otif_wilson_lo*100:.1f}-{r.otif_wilson_hi*100:.1f}",'%') for r in cty.itertuples()]+[kn(f'{r.city} OTIF account-cluster bootstrap CI',f"{r.otif_clusterboot_lo*100:.1f}-{r.otif_clusterboot_hi*100:.1f}",'%') for r in cty.itertuples()]+
  [kn(f'{r.city} orders',r.orders,'orders') for r in cty.itertuples()]+
  [kn('Chi-square p, OTIF by city (unadjusted)',chi[1],'p'),kn('Adjusted OR Vadodara vs Surat (OTIF)',ra['Vadodara']['OR'],'odds ratio'),kn('Adjusted OR Ahmedabad vs Surat (OTIF)',ra['Ahmedabad']['OR'],'odds ratio'),kn('Joint city cluster-robust Wald p (OTIF, adjusted)',ra['Wald_cluster_city_p'],'p'),kn('Joint city LR p (OTIF, adjusted; unclustered, anti-conservative, not for inference)',ra['LR_city_p'],'p')]+[kn(f'Adjusted OR {c_} vs Surat ({m_})',res[k_][c_]['OR'],'odds ratio') for k_,m_ in [('on_time','OT'),('in_full','IF')] for c_ in ['Ahmedabad','Vadodara']]+[kn(f'Adjusted OR {c_} vs Surat ({m_}) 95% CI',f"{res[k_][c_]['lo']:.2f}-{res[k_][c_]['hi']:.2f}",'odds ratio') for k_,m_ in [('on_time','OT'),('in_full','IF')] for c_ in ['Ahmedabad','Vadodara']]+[kn(f'Joint city Wald p ({m_})',res[k_]['Wald_cluster_city_p'],'p') for k_,m_ in [('on_time','OT'),('in_full','IF')]]+[kn('Design matrix condition number (chain+city dummies)',cond,'cond'),kn('Orders for +/-3pp CI at a new city',n_ci3,'orders')],
 method="City OT/IF/OTIF with Wilson CIs and account-cluster bootstrap CIs (2000 resamples, seed 42), compared with the order-weighted mean target. Unadjusted chi-square. Mix-adjusted logistic regression (order grain) with chain fixed effects, lines per order, log order qty, lead time, Dairy/Food presence, weekday; SE clustered on account. Customer fixed effects were not used because customer = chain x city would be perfectly collinear with city; chain FE are identified because 5 chains operate in all 3 cities and 10 in two. Surat = reference. Adjusted rates by average predictive standardisation.",
 assumptions=["Chain FE adequately proxy chain-specific service levels","Cluster SE rest on 35 accounts (11-12 per city), so are approximate; account-cluster bootstrap CIs are much wider than Wilson CIs"],
 caveats=["Only 3 cities and 6 months: no basis to generalise to a fourth city","City is confounded with warehouse/route which is not observed","Three cities; city effects are not causal"],
 confidence={'level':'medium','reason':'Large order counts per city, but only 11-12 accounts per city so cluster uncertainty is material; generalisation to new cities is not supported'},
 decision_implication=f"Hold expansion. Gate (proposal): open a new city only when (1) network trailing-3-month OTIF is within 10pp of its order-weighted target (about {(o.otif_target.mean()-0.10)*100:.0f}% on current targets), with the Wilson lower bound above that; (2) no existing account more than 25pp below its own target; (3) a pilot of at least about {n_ci3:,} orders keeps the new city inside that band (+/-3pp CI).",
 rework_notes='Round-1 rework: added cluster-robust joint Wald p for city (OTIF, OT, IF) and explained the unclustered LR p as anti-conservative; added adjusted OT and IF city ORs and CIs to answer and key_numbers.',
 tables={'city':cty.round(4).to_dict('records'),'adjusted_models':res,'chain_city_presence':ct.astype(int).to_dict()})
