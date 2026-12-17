import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.formula.api as smf
o, l, c, p, t, d = load()
M = {'on_time':'ot_target','in_full':'if_target','otif':'otif_target'}
# category mix per order
mix = l.assign(dairy=(l.category=='Dairy'), food=(l.category=='Food'), bev=(l.category=='Beverages')).groupby('order_id')[['dairy','food','bev']].mean()
o = o.join(mix, on='order_id')
o['weekday'] = o.order_placement_date.dt.day_name()
o['log_qty'] = np.log(o.order_qty); o['multi'] = (o.n_lines>1).astype(int)
# city table
rows=[]
for city, x in o.groupby('city'):
    for m,tc in M.items():
        s=int(x[m].sum()); n=len(x); lo,hi=wilson(s,n)
        rows.append(dict(city=city, metric=m, n=n, rate=s/n, ci_lo=float(lo), ci_hi=float(hi), target=x[tc].mean(), gap_pp=(s/n-x[tc].mean())*100, n_accounts=x.customer_id.nunique()))
ct = pd.DataFrame(rows); print(ct.round(4))
# unadjusted tests
tests={}
for m in M:
    tab = pd.crosstab(o.city, o[m]); chi,pv,dof,_ = stats.chi2_contingency(tab); tests[m]=dict(chi2=chi,p=pv,dof=dof)
# account-level Kruskal-Wallis on OTIF (account as unit, n=35)
acc = o.groupby(['customer_id','chain','city']).agg(otif=('otif','mean'), ot=('on_time','mean'), inf=('in_full','mean'), n=('otif','size')).reset_index()
kw = stats.kruskal(*[x.otif.values for _,x in acc.groupby('city')])
# chain-city collinearity
chain_city = pd.crosstab(acc.chain, acc.city)
print(chain_city)
# mix-adjusted logistic, cluster-robust by customer, chain FE + city (city identified within chain)
f = "{y} ~ C(city, Treatment('Ahmedabad')) + C(chain) + C(lead_time_days) + n_lines + log_qty + dairy + food + C(weekday)"
adj = {}
for m in M:
    mod = smf.logit(f.format(y=m), data=o).fit(disp=0, cov_type='cluster', cov_kwds={'groups':o.customer_id})
    res={}
    for city in ['Surat','Vadodara']:
        k = f"C(city, Treatment('Ahmedabad'))[T.{city}]"
        b, se = mod.params[k], mod.bse[k]
        res[city]=dict(OR=np.exp(b), lo=np.exp(b-1.96*se), hi=np.exp(b+1.96*se), p=mod.pvalues[k])
        # average marginal effect in pp
    pr0 = mod.predict(o.assign(city='Ahmedabad')).mean()
    for city in ['Surat','Vadodara']:
        pc = mod.predict(o.assign(city=city)).mean(); res[city]['AME_pp']=(pc-pr0)*100
    # joint Wald on city
    w = mod.wald_test([f"C(city, Treatment('Ahmedabad'))[T.Surat] = 0", f"C(city, Treatment('Ahmedabad'))[T.Vadodara] = 0"], scalar=True)
    res['wald_p']=float(w.pvalue); adj[m]=res
# collinearity check: condition number & alt model without chain FE
alt={}
for m in M:
    mod = smf.logit(f"{m} ~ C(city, Treatment('Ahmedabad')) + C(lead_time_days) + n_lines + log_qty + dairy + food + C(weekday)", data=o).fit(disp=0, cov_type='cluster', cov_kwds={'groups':o.customer_id})
    alt[m]={c_:float(np.exp(mod.params[f"C(city, Treatment('Ahmedabad'))[T.{c_}]"])) for c_ in ['Surat','Vadodara']}
# within-chain permutation test of city OTIF spread (accounts as units)
rng=np.random.default_rng(SEED)
def spread(df): 
    g=df.groupby('city').apply(lambda x: np.average(x.otif, weights=x.n)); return g.max()-g.min()
obs=spread(acc); perm=[]
for _ in range(5000):
    a=acc.copy(); a['city']=a.groupby('chain')['city'].transform(lambda s: rng.permutation(s.values)); perm.append(spread(a))
p_perm=(np.sum(np.array(perm)>=obs)+1)/(len(perm)+1)
print(tests, kw, adj, alt, obs, p_perm)
# expansion gate: network OTIF gap to target
net=o.otif.mean(); tgt=o.otif_target.mean()
cities_otif = {r['city']:r['rate'] for r in rows if r['metric']=='otif'}
max_spread_pp=(max(cities_otif.values())-min(cities_otif.values()))*100
need=int(np.ceil((tgt-net)*len(o)/6))  # extra OTIF orders per month to reach target
gate = {"G1":"Network OTIF (order-weighted) >= own-target mean minus 5pp for 3 consecutive months, i.e. >= %.0f%% on current mix"%((tgt-0.05)*100),
        "G2":">= 80% of accounts (28 of 35) at or above own OTIF target on a rolling 3-month basis, with the lower 95%% CI of each city's OTIF above target minus 5pp",
        "G3":"Between-city OTIF spread <= 3pp (adjusted OR CI for any city includes 1)",
        "G4":"Pilot a new city at ring-fenced volume (e.g. <=10% of network orders) for 12 weeks with weekly OTIF tracking"}
g = adj['otif']
save('q05',
 answer=(f"No city is near target: OTIF Surat {cities_otif['Surat']*100:.1f}%, Ahmedabad {cities_otif['Ahmedabad']*100:.1f}%, Vadodara {cities_otif['Vadodara']*100:.1f}% against an order-weighted target of about {tgt*100:.0f}%; the between-city spread is only {max_spread_pp:.1f}pp. "
         f"After controlling for chain, lead time, lines, size, category mix and weekday (logistic, SEs clustered by account), city effects on OTIF are small: Surat OR {g['Surat']['OR']:.2f} ({g['Surat']['lo']:.2f}-{g['Surat']['hi']:.2f}), Vadodara OR {g['Vadodara']['OR']:.2f} ({g['Vadodara']['lo']:.2f}-{g['Vadodara']['hi']:.2f}) vs Ahmedabad; joint Wald p={g['wald_p']:.2g}, within-chain permutation p={p_perm:.2g}; the crude city difference (chi-square p={tests['otif']['p']:.2g}) reflects which chains operate in which city and does not survive chain control. "
         f"Recommendation: HOLD expansion until the gate (network OTIF within 5pp of target for 3 months, >=80% of accounts at target, city spread <=3pp) is met; the problem is network-wide, not a city problem."),
 key_numbers=[kn('OTIF Surat',cities_otif['Surat'],'fraction'),kn('OTIF Ahmedabad',cities_otif['Ahmedabad'],'fraction'),kn('OTIF Vadodara',cities_otif['Vadodara'],'fraction'),kn('Orders per city (Surat/Ahmedabad/Vadodara)',[int((o.city==c_).sum()) for c_ in ['Surat','Ahmedabad','Vadodara']],'orders'),
  kn('Between-city OTIF spread',max_spread_pp,'pp'),kn('Network OTIF target (order-weighted)',tgt,'fraction'),kn('Adjusted OR Surat vs Ahmedabad (OTIF)',g['Surat']['OR'],'odds ratio'),kn('Adjusted OR Vadodara vs Ahmedabad (OTIF)',g['Vadodara']['OR'],'odds ratio'),
  kn('Surat AME vs Ahmedabad (OTIF)',g['Surat']['AME_pp'],'pp'),kn('Vadodara AME vs Ahmedabad (OTIF)',g['Vadodara']['AME_pp'],'pp'),kn('Wald p (city, OTIF)',g['wald_p'],'p'),kn('Within-chain permutation p (OTIF spread)',p_perm,'p'),kn('Extra OTIF orders needed per month to reach target',need,'orders/month')],
 method="City OT/IF/OTIF with Wilson CIs vs order-weighted own targets; chi-square across cities; account-level Kruskal-Wallis (n=35); mix-adjusted logistic regression with chain fixed effects + city (city identified because every chain operates in 2-3 cities; customer fixed effects would absorb city entirely), cluster-robust SEs by account; average marginal effects; within-chain permutation of city labels across accounts (5,000, seed 42) as a design-based check; model without chain FE as sensitivity.",
 assumptions=["City is identified only from within-chain variation: chains present in all 3 cities or 2 cities (see chain_city table)","Order attributes (lead time, lines, qty, category mix, weekday) are the available mix; unobserved supply/route factors are not controlled"],
 caveats=["Only 3 cities and 6 months: a 3-city comparison cannot predict a 4th city","City and account are nested: 35 clusters, effective n for city comparisons is small","City test power: spread under ~3pp is not distinguishable from noise at account level","No capacity, carrier or stock data"],
 confidence={'level':'medium','reason':'City description is precise, but inference to a new city rests on 3 cities and 35 clusters; adjusted effects consistent across specifications.'},
 decision_implication="HOLD city expansion. Gate: " + "; ".join(gate.values()),
 tables={'city_metrics':ct.round(5).to_dict('records'),'unadjusted_tests':tests,'account_KW_otif':dict(H=kw.statistic,p=kw.pvalue),'adjusted_models':adj,'sensitivity_no_chain_FE_OR':alt,'chain_by_city_accounts':chain_city.reset_index().to_dict('records'),'permutation':dict(observed_spread=obs,p=p_perm),'gate':gate})
