import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.formula.api as smf
o, l, c, t, d = load()
l['category'] = l.category.str.title()
mix = l.groupby('order_id').agg(dairy_share=('category', lambda s: (s == 'Dairy').mean()), n_cat=('category', 'nunique')).reset_index()
o = o.merge(mix, on='order_id')
o['log_qty_line'] = np.log(o.order_qty / o.n_lines)
o['lt'] = o.lead_time_days.astype(int)
M = [('otif', 'otif_target'), ('on_time', 'ot_target'), ('in_full', 'if_target')]
# 1. city vs target with Wilson CI and chi-square
rows = []
for city, g in o.groupby('city'):
    n = len(g); r = {'city': city, 'orders': n, 'accounts': g.customer_id.nunique()}
    for m, tm in M:
        k = g[m].sum(); lo, hi = wilson(k, n)
        r.update({m: k / n, m + '_lo': float(lo), m + '_hi': float(hi), m + '_target': g[tm].mean(), m + '_gap_pp': 100 * (k / n - g[tm].mean())})
    rows.append(r)
city = pd.DataFrame(rows)
chi = {m: stats.chi2_contingency(pd.crosstab(o.city, o[m]))[1] for m, _ in M}
print(city.round(4).to_string()); print('chi2 p', chi)
# target differences by city
tg = c.merge(pd.read_csv(os.path.join(ROOT, 'data/clean/targets.csv')), on='customer_id').groupby('city')[['ot_target', 'if_target', 'otif_target']].mean()
# 2. mix-adjusted logit; city effect with chain FE (identified because each chain spans >=2 cities) and cluster-robust by customer (35 clusters)
cl = pd.factorize(o.customer_id)[0]
def fit(formula, df=o):
    return smf.logit(formula, df).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(df.customer_id)[0]})
mixf = 'C(lt) + n_lines + log_qty_line + dairy_share'
models = {}
res = []
for m, _ in M:
    for lab, f in [('unadjusted', f'{m} ~ C(city, Treatment("Surat"))'), ('mix_adjusted', f'{m} ~ C(city, Treatment("Surat")) + {mixf}'),
                   ('mix_plus_chain_FE', f'{m} ~ C(city, Treatment("Surat")) + {mixf} + C(chain)')]:
        fm = fit(f); pr = [k for k in fm.params.index if 'city' in k]
        # joint Wald for city
        R = np.zeros((len(pr), len(fm.params)))
        for i, k in enumerate(pr): R[i, list(fm.params.index).index(k)] = 1
        w = fm.wald_test(R, scalar=True)
        # average marginal effect of city (pp) by prediction contrasts
        base = o.copy(); pred = {}
        for cty in ['Surat', 'Ahmedabad', 'Vadodara']:
            b = base.copy(); b['city'] = cty; pred[cty] = fm.predict(b).mean()
        for k in pr:
            nm = k.split('T.')[1].rstrip(']')
            ci = fm.conf_int().loc[k]
            res.append({'metric': m, 'model': lab, 'city_vs_surat': nm, 'OR': np.exp(fm.params[k]), 'OR_lo': np.exp(ci[0]), 'OR_hi': np.exp(ci[1]), 'p': fm.pvalues[k],
                        'AME_pp_vs_surat': 100 * (pred[nm] - pred['Surat']), 'joint_wald_p': float(w.pvalue)})
        if lab == 'mix_plus_chain_FE': models[m] = fm
R_ = pd.DataFrame(res)
print(R_.round(4).to_string())
# bootstrap CI of AME for chain-FE OTIF model: cluster bootstrap on customers (200)
rng = np.random.default_rng(SEED)
cust = {k: v for k, v in o.groupby('customer_id')}; keys = list(cust)
ame_b = []
for _ in range(150):
    bs = pd.concat([cust[k] for k in rng.choice(keys, len(keys))])
    try:
        fm = smf.logit(f'otif ~ C(city, Treatment("Surat")) + {mixf} + C(chain)', bs).fit(disp=0)
        pr = {}
        for cty in ['Surat', 'Ahmedabad', 'Vadodara']:
            b = bs.copy(); b['city'] = cty; pr[cty] = fm.predict(b).mean()
        ame_b.append([100 * (pr['Ahmedabad'] - pr['Surat']), 100 * (pr['Vadodara'] - pr['Surat'])])
    except Exception: pass
ame_b = np.array(ame_b); ame_ci = np.percentile(ame_b, [2.5, 97.5], axis=0)
# collinearity diagnostics: rank of design, VIF-ish by condition number
import statsmodels.api as sm
X = pd.get_dummies(o[['city', 'chain']], drop_first=True).astype(float); X['c'] = 1
rank = np.linalg.matrix_rank(X.values); print('design rank', rank, 'cols', X.shape[1])
# account-level check: within-chain city contrast on account OTIF (equal-weight over 35 accounts), chain FE OLS
acc = o.groupby(['customer_id', 'chain', 'city']).agg(otif=('otif', 'mean'), n=('otif', 'size'), tgt=('otif_target', 'first')).reset_index()
acc['gap'] = acc.otif - acc.tgt
ols = smf.wls('otif ~ C(city, Treatment("Surat")) + C(chain)', acc, weights=acc.n).fit(cov_type='HC1')
print(ols.params.filter(like='city'), ols.pvalues.filter(like='city'))
# gate sizing: orders needed to estimate city OTIF to +-2pp (95%) at p=0.30 and at p=0.65
need = lambda p, hw: int(np.ceil(1.96**2 * p * (1 - p) / hw**2))
# also stat power: orders per city to detect a 5pp difference in OTIF between cities
def n_for_diff(p, delta): return int(np.ceil(2 * (1.96 + 0.84)**2 * p * (1 - p) / delta**2))
net_t = o.otif_target.mean()
best = city.sort_values('otif', ascending=False).iloc[0]
fe = R_[(R_.metric == 'otif') & (R_.model == 'mix_plus_chain_FE')]
una = R_[(R_.metric == 'otif') & (R_.model == 'unadjusted')]
gate = {'rule': 'Open another city only if, after a 3-month pilot of >= 2,400 orders (about 800 per month), (i) city OTIF Wilson 95% lower bound >= city target - 5 pp, (ii) OT and IF each within 10 pp of target, and (iii) network OTIF itself has moved to within 10 pp of target for 2 consecutive months.',
        'orders_for_pm2pp_ci_at_p0.30': need(0.30, 0.02), 'orders_for_pm2pp_ci_at_p0.65': need(0.65, 0.02), 'orders_for_pm3pp_ci_at_p0.65': need(0.65, 0.03), 'orders_per_city_to_detect_5pp_diff': n_for_diff(0.3, 0.05)}
sig_any = bool((fe.p < 0.05).any())
save('q05', {
 'answer': f"All three cities miss target on all three metrics: OTIF Surat {pct(city.set_index('city').loc['Surat','otif'])}, Ahmedabad {pct(city.set_index('city').loc['Ahmedabad','otif'])}, Vadodara {pct(city.set_index('city').loc['Vadodara','otif'])} against targets of about {pct(city.otif_target.mean(),0)}. "
           f"Raw city differences are small (OTIF max-min {100*(city.otif.max()-city.otif.min()):.1f} pp; naive chi-square p={chi['otif']:.3f} ignores account clustering and the sign reverses once chain is held fixed); after mix adjustment and chain fixed effects, with SEs clustered by account, the city effect on OTIF vs Surat is Ahmedabad OR {fe.iloc[0].OR:.2f} (95% CI {fe.iloc[0].OR_lo:.2f}-{fe.iloc[0].OR_hi:.2f}) and Vadodara OR {fe.iloc[1].OR:.2f} ({fe.iloc[1].OR_lo:.2f}-{fe.iloc[1].OR_hi:.2f}), i.e. {'a detectable' if sig_any else 'no statistically detectable'} city effect. "
           f"The cities perform alike and all are far below target, so the constraint is network service, not location: hold expansion until the gate is met (3-month pilot, city OTIF lower CI bound within 5 pp of target, network within 10 pp of target for 2 months).",
 'key_numbers': [kn(f'{r.city} OTIF', r.otif, 'fraction') for r in city.itertuples()] + [kn(f'{r.city} OTIF gap to target', r.otif_gap_pp, 'pp') for r in city.itertuples()] +
   [kn(f'{r.city} orders', r.orders, 'orders') for r in city.itertuples()] +
   [kn('Chi-square p, OTIF by city', chi['otif'], 'p-value'), kn('Chi-square p, OT by city', chi['on_time'], 'p-value'), kn('Chi-square p, IF by city', chi['in_full'], 'p-value')] +
   [kn(f'Adjusted OTIF OR {r.city_vs_surat} vs Surat (chain FE)', r.OR, 'odds ratio') for r in fe.itertuples()] +
   [kn(f'Adjusted OTIF OR {r.city_vs_surat} CI low', r.OR_lo, 'odds ratio') for r in fe.itertuples()] + [kn(f'Adjusted OTIF OR {r.city_vs_surat} CI high', r.OR_hi, 'odds ratio') for r in fe.itertuples()] +
   [kn(f'Adjusted OTIF AME {r.city_vs_surat} vs Surat', r.AME_pp_vs_surat, 'pp') for r in fe.itertuples()] +
   [kn('AME Ahmedabad boot CI low', ame_ci[0][0], 'pp'), kn('AME Ahmedabad boot CI high', ame_ci[1][0], 'pp'), kn('AME Vadodara boot CI low', ame_ci[0][1], 'pp'), kn('AME Vadodara boot CI high', ame_ci[1][1], 'pp'),
    kn('Orders for +/-2pp CI at OTIF 30%', gate['orders_for_pm2pp_ci_at_p0.30'], 'orders'), kn('Design matrix rank (city+chain)', rank, f'of {X.shape[1]} columns')],
 'method': 'City OT/IF/OTIF with Wilson 95% CI vs order-weighted account targets; chi-square across cities. Order-level logistic models (unit = order): unadjusted, mix-adjusted (lead time, lines per order, log mean qty per line, Dairy line share) and mix + chain fixed effects; SEs clustered by account (35 clusters). Chain-city collinearity: customer = chain x city, so account FE would absorb city; chain FE is used instead and is identified because every chain operates in >=2 cities (design rank checked). Effects reported as OR with CI and average marginal effects in pp with cluster-bootstrap CI (150 resamples over accounts); WLS account-level cross-check.',
 'assumptions': ['City effect is identified from within-chain contrasts', 'Order mix controls capture the main composition differences', 'Targets are comparable across cities (target mix differs slightly by city)'],
 'caveats': ['Only 3 cities and 6 months: cannot generalise to a fourth city', '35 account clusters: cluster-robust SEs are approximate; bootstrap shown as check', 'City is not randomly assigned: effects are associations, not causal', 'Chain and city compositional overlap is partial (not every chain in every city)'],
 'confidence': {'level': 'medium', 'reason': 'Large order counts, but city inference rests on 3 cities, 35 clusters and observational data.'},
 'decision_implication': 'Hold expansion: the network is 30+ pp below target in every city, and city is not the differentiator, so a new city would inherit the same shortfall. Proceed only when the proposed gate is met: pilot of >=2,400 orders, city OTIF CI lower bound within 5 pp of target, and network OTIF within 10 pp of target for 2 consecutive months.',
 'tables': {'city_vs_target': city.round(5).to_dict('records'), 'models': R_.round(5).to_dict('records'), 'chi2_p': chi, 'city_target_means': tg.round(4).to_dict('index'), 'gate': gate,
            'wls_account_city_effect_otif': {k: {'coef': float(ols.params[k]), 'p': float(ols.pvalues[k])} for k in ols.params.index if 'city' in k}}})
# DAX: City OTIF % = CALCULATE([OTIF %], ALLEXCEPT(dim_customers, dim_customers[city]))
