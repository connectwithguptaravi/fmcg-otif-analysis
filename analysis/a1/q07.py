import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
o, l, c, t, d = load()
l['category'] = l.category.str.title()
mix = l.groupby('order_id').agg(dairy_share=('category', lambda s: (s == 'Dairy').mean()), n_cat=('category', 'nunique'), has_food=('category', lambda s: int((s == 'Food').any())), has_bev=('category', lambda s: int((s == 'Beverages').any()))).reset_index()
o = o.merge(mix, on='order_id')
o['log_qty_line'] = np.log(o.order_qty / o.n_lines); o['log_qty'] = np.log(o.order_qty)
o['lt'] = o.lead_time_days.astype(int); o['nl'] = o.n_lines.clip(upper=6)   # 6+ pooled (small cells), used for descriptives
o['nl4'] = pd.Categorical(o.n_lines.clip(upper=4).map({1: '1', 2: '2', 3: '3', 4: '4+'}), ['1', '2', '3', '4+'])  # lines as categorical, 1 line = reference
o['weekday'] = pd.Categorical(o.weekday, ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
o['month_n'] = o.order_placement_date.dt.month
print('corr n_lines vs log_qty', np.corrcoef(o.n_lines, o.log_qty)[0, 1], 'vs log_qty_line', np.corrcoef(o.n_lines, o.log_qty_line)[0, 1])
grp = lambda df: pd.factorize(df.customer_id)[0]
def fit(f, df):
    return smf.logit(f, df).fit(disp=0, cov_type='cluster', cov_kwds={'groups': grp(df)})
F_FE = 'otif ~ C(lt) + C(nl4) + log_qty_line + C(weekday) + dairy_share + n_cat + C(customer_id)'
F_POOL = 'otif ~ C(lt) + C(nl4) + log_qty_line + C(weekday) + dairy_share + n_cat + C(city, Treatment("Surat"))'
fe = fit(F_FE, o); pool = fit(F_POOL, o)
def wald(fm, prefix):
    names = [k for k in fm.params.index if k.startswith(prefix)]
    R = np.zeros((len(names), len(fm.params)))
    for i, k in enumerate(names): R[i, list(fm.params.index).index(k)] = 1
    w = fm.wald_test(R, scalar=True); return float(w.pvalue), len(names)
rows = []
def add(fm, key, label, unit, scale=1.0):
    b = fm.params[key] * scale; ci = fm.conf_int().loc[key] * scale
    rows.append({'factor': label, 'term': key, 'unit': unit, 'OR': np.exp(b), 'OR_lo': np.exp(ci[0]), 'OR_hi': np.exp(ci[1]), 'p': fm.pvalues[key]})
for k in fe.params.index:
    if k.startswith('C(nl4)'): add(fe, k, 'Lines per order', k.split('[T.')[1].rstrip(']') + ' lines vs 1 line (OTIF odds ratio; <1 = more failure)')
add(fe, 'log_qty_line', 'Mean qty per line', 'per +1 log unit (x2.7)')
add(fe, 'dairy_share', 'Dairy share of lines', '0% -> 100% Dairy')
add(fe, 'n_cat', 'Distinct categories in order', 'per +1 category')
for k in fe.params.index:
    if k.startswith('C(lt)'): add(fe, k, 'Lead time', k.split('[T.')[1].rstrip(']') + ' days vs 1 day')
    if k.startswith('C(weekday)'): add(fe, k, 'Weekday', k.split('[T.')[1].rstrip(']') + ' vs Monday')
for k in pool.params.index:
    if 'city' in k: add(pool, k, 'City (pooled model, no customer FE)', k.split('T.')[1].rstrip(']') + ' vs Surat')
R = pd.DataFrame(rows); R['failure_OR'] = 1 / R.OR; R['failure_OR_lo'] = 1 / R.OR_hi; R['failure_OR_hi'] = 1 / R.OR_lo
joint = {'Lead time': wald(fe, 'C(lt)'), 'Weekday': wald(fe, 'C(weekday)'), 'City (pooled)': wald(pool, 'C(city'), 'Lines per order': wald(fe, 'C(nl4)'),
         'Mean qty per line': (fe.pvalues['log_qty_line'], 1), 'Dairy share': (fe.pvalues['dairy_share'], 1), 'Distinct categories': (fe.pvalues['n_cat'], 1)}
J = pd.DataFrame([{'factor': k, 'joint_p': v[0], 'df': v[1]} for k, v in joint.items()])
J['p_holm'] = holm(J.joint_p.values); J['significant_holm'] = J.p_holm < 0.05
print(R.round(4).to_string()); print(J.round(4))
# sensitivity: total order size instead of (lines, mean qty)
sens = fit('otif ~ C(lt) + log_qty + C(weekday) + dairy_share + C(customer_id)', o)
sens_row = {'log_qty_OR_per_logunit': float(np.exp(sens.params['log_qty'])), 'ci': [float(x) for x in np.exp(sens.conf_int().loc['log_qty'])], 'p': float(sens.pvalues['log_qty'])}
# OT-only / IF-only account-FE models by lines category, plus raw and account-demeaned rates by lines
def fe_or(outcome):
    m = fit(F_FE.replace('otif ~', outcome + ' ~'), o)
    out = {}
    for k in ['2', '3', '4+']:
        key = f'C(nl4)[T.{k}]'; ci = m.conf_int().loc[key]
        out[k] = {'OR': float(np.exp(m.params[key])), 'lo': float(np.exp(ci[0])), 'hi': float(np.exp(ci[1])), 'p': float(m.pvalues[key])}
    return out
or_ot = fe_or('on_time'); or_if = fe_or('in_full')
for m_ in ['otif', 'on_time', 'in_full']: o[m_ + '_dm'] = o[m_] - o.groupby('customer_id')[m_].transform('mean')
by_lines = o.groupby('nl4', observed=True).agg(orders=('otif', 'size'), otif=('otif', 'mean'), on_time=('on_time', 'mean'), in_full=('in_full', 'mean'),
                                              otif_dm_pp=('otif_dm', lambda x: 100 * x.mean()), ot_dm_pp=('on_time_dm', lambda x: 100 * x.mean()), if_dm_pp=('in_full_dm', lambda x: 100 * x.mean())).reset_index()
by_lines['nl4'] = by_lines.nl4.astype(str)
n4 = int((o.n_lines >= 4).sum()); n1 = int((o.n_lines == 1).sum())
print(by_lines.round(3).to_string()); print('OT ORs', or_ot, 'IF ORs', or_if)
# holdout: train Mar-Jul, test Aug
tr = o[o.month_n < 8]; te = o[o.month_n == 8]
mh = smf.logit(F_FE, tr).fit(disp=0)
te_ok = te[te.customer_id.isin(tr.customer_id.unique())]
auc_tr = roc_auc_score(tr.otif, mh.predict(tr)); auc_te = roc_auc_score(te_ok.otif, mh.predict(te_ok))
# baselines: customer-only
mc = smf.logit('otif ~ C(customer_id)', tr).fit(disp=0); auc_c = roc_auc_score(te_ok.otif, mc.predict(te_ok))
auc_all = roc_auc_score(o.otif, fe.predict(o))
# customer-level variance: ICC of otif across customers (cluster structure)
icc_between = o.groupby('customer_id').otif.mean().var()
# Pseudo R2 and brier on holdout
brier = float(np.mean((te_ok.otif - mh.predict(te_ok))**2)); brier_base = float(np.mean((te_ok.otif - tr.otif.mean())**2))
print('AUC train/test/cust-only', auc_tr, auc_te, auc_c, 'full', auc_all, 'brier', brier, brier_base)
sigf = J[J.significant_holm].factor.tolist(); nsf = J[~J.significant_holm].factor.tolist()
def r1(f): return R[R.factor == f].iloc[0]
LN = R[R.factor == 'Lines per order'].set_index('term'); l2, l3, l4 = LN.iloc[0], LN.iloc[1], LN.iloc[2]
ql, ds = r1('Mean qty per line'), r1('Dairy share of lines')
bl = by_lines.set_index('nl4')
lt = R[R.factor == 'Lead time']
save('q07', {
 'answer': f"Using order-level logistic regression with account fixed effects and account-clustered SEs ({len(o):,} orders, 35 accounts), lines per order is the factor that matters, and more lines means MORE failure: OTIF failure odds are {l4.failure_OR:.2f}x higher (95% CI {l4.failure_OR_lo:.2f}-{l4.failure_OR_hi:.2f}) for 4+ line orders than 1-line orders, while 2 and 3 lines are not worse than 1 line (failure OR {l2.failure_OR:.2f}, p={l2.p:.3f}, and {l3.failure_OR:.2f}, p={l3.p:.2f}; joint lines test p={joint['Lines per order'][0]:.1e}). Within-account OTIF is {bl.loc['4+','otif_dm_pp']:+.1f} pp for 4+ lines vs {bl.loc['1','otif_dm_pp']:+.1f}, {bl.loc['2','otif_dm_pp']:+.1f} and {bl.loc['3','otif_dm_pp']:+.1f} pp for 1, 2, 3 lines; {n4:,} orders have 4+ lines. "
           f"After Holm correction the significant factors are: {', '.join(sigf) if sigf else 'none'}; not distinguishable from noise: {', '.join(nsf)} (lead time 3 vs 1 day OR {lt.iloc[1].OR:.2f}, CI {lt.iloc[1].OR_lo:.2f}-{lt.iloc[1].OR_hi:.2f}; weekday joint p={joint['Weekday'][0]:.2f}; city joint p={joint['City (pooled)'][0]:.2f}). Mean quantity per line is not significant (OTIF OR {ql.OR:.2f} per log unit, p={ql.p:.2f}). "
           f"Discrimination is modest: AUC {auc_te:.3f} on August orders, only slightly above an account-only model ({auc_c:.3f}). "
           f"Caveat on splitting: single-line orders are the least on time (OT {pct(bl.loc['1','on_time'],0)} at 1 line vs {pct(bl.loc['4+','on_time'],0)} at 4+; in-full {pct(bl.loc['1','in_full'],0)} vs {pct(bl.loc['4+','in_full'],0)}), so splitting 2-3 line orders into singles would likely lower OT; nudge only orders with 4+ lines and measure OTIF, not IF alone.",
 'key_numbers': [kn('4+ vs 1 line OTIF OR', l4.OR, 'odds ratio'), kn('4+ vs 1 line failure OR', l4.failure_OR, 'odds ratio (failure)'), kn('4+ vs 1 line failure OR CI low', l4.failure_OR_lo, 'odds ratio'), kn('4+ vs 1 line failure OR CI high', l4.failure_OR_hi, 'odds ratio'), kn('4+ vs 1 line p', l4.p, 'p-value'), kn('3 vs 1 line failure OR', l3.failure_OR, 'odds ratio (failure)'), kn('2 vs 1 line failure OR', l2.failure_OR, 'odds ratio (failure)'), kn('Lines joint Wald p (3 df)', joint['Lines per order'][0], 'p-value'), kn('Orders with 4+ lines', n4, 'orders'), kn('Orders with 1 line', n1, 'orders'), kn('On-time rate 1-line orders', bl.loc['1','on_time'], 'fraction'), kn('On-time rate 4+ line orders', bl.loc['4+','on_time'], 'fraction'),
   kn('Mean qty per line OR (per log unit)', ql.OR, 'odds ratio'), kn('Mean qty per line p', ql.p, 'p-value'), kn('Dairy share OR (0->100%)', ds.OR, 'odds ratio'), kn('Dairy share p', ds.p, 'p-value'),
   kn('Lead time 2 vs 1 day OR', lt.iloc[0].OR, 'odds ratio'), kn('Lead time 3 vs 1 day OR', lt.iloc[1].OR, 'odds ratio'), kn('Lead time joint Wald p', joint['Lead time'][0], 'p-value'),
   kn('Weekday joint Wald p', joint['Weekday'][0], 'p-value'), kn('City joint Wald p (pooled model)', joint['City (pooled)'][0], 'p-value'),
   kn('AUC holdout (Aug)', auc_te, 'AUC'), kn('AUC train (Mar-Jul)', auc_tr, 'AUC'), kn('AUC customer-only baseline (Aug)', auc_c, 'AUC'), kn('AUC full-sample', auc_all, 'AUC'),
   kn('Brier holdout model', brier, 'score'), kn('Brier holdout base rate', brier_base, 'score'), kn('Orders', len(o), 'orders'), kn('Orders in Aug holdout', len(te_ok), 'orders')],
 'method': 'Unit = order. Outcome OTIF. Logit with customer (account) fixed effects for lead time (1/2/3 days), lines per order as categorical (1, 2, 3, 4+; 1 = reference), log mean quantity per line, weekday, Dairy share of lines, number of categories; SE clustered by account. City is absorbed by account FE, so city is tested in a separate pooled model (city + same controls, clustered SE). Joint Wald tests per factor with Holm correction across 7 factors. Order size sensitivity with log total quantity. Holdout: fit on Mar-Jul orders, AUC and Brier on August orders.',
 'assumptions': ['Order-level OTIF depends on observed order design factors plus account-level baselines (FE)', 'Lines per order entered as categorical (1/2/3/4+) because the effect is not monotone or linear; log quantity per line linear on the logit scale', 'Quantity per line used instead of total quantity to avoid collinearity with lines per order (sensitivity run)'],
 'caveats': ['Associations, not causes: customers choose order design, so splitting orders may not produce the modeled effect', 'No inventory or capacity data; factors cannot capture supply-side drivers', 'Mechanically more lines mean more chances to fail (see Q10)', 'Order OT is an order-level event (one agreed and one actual date per order; lead note round 1) and rises with lines per order: the mechanism is not observed, treat as a pattern not a cause', 'Splitting is untested; a split order becomes several orders with their own OT outcome', 'City effect rests on 3 cities with 35 clusters'],
 'confidence': {'level': 'medium', 'reason': 'Large sample and a clear holdout, but modest AUC and observational design limit causal interpretation.'},
 'decision_implication': f'Nudge customers to split orders only where they have 4+ lines (the only group with higher failure odds; {n4:,} orders in the period); do not push 2-3 line orders or single lines (1-line orders are the least on time), and track OTIF, not IF alone, in any pilot. Do not invest in changing lead-time minimums, weekday cut-offs or city policy on the evidence of this model, since those effects are not statistically distinguishable from zero.',
 'rework_notes': 'Round 1: failure direction stated explicitly (failure OR alongside OTIF OR); lines refit as categorical 1/2/3/4+ with joint test; added OT-only and IF-only account-FE ORs and raw/account-demeaned rates by lines; nudge restricted to 4+ line orders with single-line OT caveat; decision text now names the 4+ threshold.',
 'tables': {'lines_effect_by_outcome': {'OT_only': or_ot, 'IF_only': or_if}, 'rates_by_lines': by_lines.round(4).to_dict('records'), 'effects': R.round(5).to_dict('records'), 'joint_tests': J.round(5).to_dict('records'), 'sensitivity_total_qty': sens_row,
            'holdout': {'auc_train': auc_tr, 'auc_test': auc_te, 'auc_customer_only_test': auc_c, 'brier': brier, 'brier_base': brier_base}}})
# DAX: OTIF by n_lines = CALCULATE([OTIF %], VALUES(fact_orders_aggregate[n_lines]))
