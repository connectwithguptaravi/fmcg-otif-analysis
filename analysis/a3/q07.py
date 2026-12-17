import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from common import _c
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
o, l, c, p, t, d = load()
l['category'] = l.category.str.title()
mix = l.assign(dairy=(l.category=='Dairy')*1, food=(l.category=='Food')*1, bev=(l.category=='Beverages')*1).groupby('order_id')[['dairy','food','bev']].max()
o = o.join(mix, on='order_id')
o['log2_qty'] = np.log2(o.order_qty)
o['cust'] = o.customer_id.astype(str)
o['lines_c'] = np.where(o.n_lines>=4,'4+',o.n_lines.astype(str))
LC = "C(lines_c, Treatment('1'))"
o['wd'] = pd.Categorical(o.weekday, ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
print(o[['n_lines','log2_qty','lead_time_days','dairy','food','bev']].corr().round(2))
# 1) fixed-effects (customer) logit; city excluded as it's absorbed by customer FE -> separate chain-FE model for city
f_main = f"otif ~ C(cust) + lead_time_days + {LC} + log2_qty + C(wd, Treatment('Monday'))"
m = smf.logit(f_main, o).fit(disp=0, cov_type='cluster', cov_kwds={'groups': o.customer_id})
mc = smf.logit(f"otif ~ C(chain) + C(city, Treatment('Surat')) + lead_time_days + {LC} + log2_qty + C(wd, Treatment('Monday'))", o).fit(disp=0, cov_type='cluster', cov_kwds={'groups': o.customer_id})
terms = {'lead_time_days (per +1 day)':'lead_time_days','2 lines vs 1':"C(lines_c, Treatment('1'))[T.2]",'3 lines vs 1':"C(lines_c, Treatment('1'))[T.3]",'4+ lines vs 1':"C(lines_c, Treatment('1'))[T.4+]",'order qty (per doubling)':'log2_qty'}
for dd in ['Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']: terms[f'weekday {dd} vs Monday'] = f"C(wd, Treatment('Monday'))[T.{dd}]"
rows = []
for lab, nm in terms.items():
    b, se = m.params[nm], m.bse[nm]; rows.append(dict(factor=lab, OR=np.exp(b), ci_lo=np.exp(b-1.96*se), ci_hi=np.exp(b+1.96*se), p=m.pvalues[nm]))
for city in ['Ahmedabad','Vadodara']:
    nm = f"C(city, Treatment('Surat'))[T.{city}]"; b, se = mc.params[nm], mc.bse[nm]
    rows.append(dict(factor=f'city {city} vs Surat (chain FE model)', OR=np.exp(b), ci_lo=np.exp(b-1.96*se), ci_hi=np.exp(b+1.96*se), p=mc.pvalues[nm]))
ft = pd.DataFrame(rows); ft['p_holm'] = holm(ft.p); ft['significant'] = ft.p_holm<0.05; F = ft.set_index('factor')
# joint weekday Wald test
wnames = [v for k,v in terms.items() if 'weekday' in k]
w = m.wald_test(', '.join(f'{n} = 0' for n in wnames), scalar=True)
# AME in pp for continuous
ame = mc.get_margeff(at='overall').summary_frame()
# category presence: bev in lieu of dairy? fine
# 2) holdout: train Mar-Jul, test Aug; logistic w/ customer FE vs GBM; baseline account-only
tr, te = o[o.order_placement_date<'2022-08-01'], o[o.order_placement_date>='2022-08-01']
ml = smf.logit(f_main, tr).fit(disp=0)
auc_lr_te = roc_auc_score(te.otif, ml.predict(te)); auc_lr_tr = roc_auc_score(tr.otif, ml.predict(tr))
mb = smf.logit("otif ~ C(cust)", tr).fit(disp=0); auc_base = roc_auc_score(te.otif, mb.predict(te))
mnone = smf.logit(f"otif ~ lead_time_days + {LC} + log2_qty + C(wd)", tr).fit(disp=0); auc_nocust = roc_auc_score(te.otif, mnone.predict(te))
# why design-only AUC is ~0.5: pooled linear lines term vs categorical lines (OTIF is non-monotone in lines: IF falls, OT rises)
mlin = smf.logit("otif ~ lead_time_days + n_lines + log2_qty + C(wd)", tr).fit(disp=0); auc_design_linear = roc_auc_score(te.otif, mlin.predict(te))
mlc = smf.logit(f"otif ~ {LC}", tr).fit(disp=0); auc_lines_cat_only = roc_auc_score(te.otif, mlc.predict(te))
mnl = smf.logit("otif ~ lead_time_days + log2_qty + C(wd)", tr).fit(disp=0); auc_design_no_lines = roc_auc_score(te.otif, mnl.predict(te))
mfe_lc = smf.logit(f"otif ~ C(cust) + {LC}", tr).fit(disp=0); auc_acct_plus_lines = roc_auc_score(te.otif, mfe_lc.predict(te))
byl = o.groupby('lines_c').agg(orders=('otif','size'), OTIF=('otif','mean'), OT=('on_time','mean'), IF=('in_full','mean')).reset_index()
byl['OTIF_lo'], byl['OTIF_hi'] = wilson(o.groupby('lines_c').otif.sum().values, byl.orders.values)
# OT-only / IF-only decomposition of the lines effect (account FE)
dec = {}
for mt in ['on_time','in_full']:
    mm_ = smf.logit(f"{mt} ~ C(cust) + lead_time_days + {LC} + log2_qty + C(wd, Treatment('Monday'))", o).fit(disp=0, cov_type='cluster', cov_kwds={'groups': o.customer_id})
    dec[mt] = {k: dict(OR=float(np.exp(mm_.params[v])), lo=float(np.exp(mm_.conf_int().loc[v,0])), hi=float(np.exp(mm_.conf_int().loc[v,1])), p=float(mm_.pvalues[v])) for k, v in terms.items() if 'lines' in k}
# sensitivity: category presence flags added (overlap with lines per order)
msens = smf.logit(f_main + " + dairy + food", o).fit(disp=0, cov_type='cluster', cov_kwds={'groups': o.customer_id})
sens_wald = msens.wald_test('dairy = 0, food = 0', scalar=True)
print(byl); print(dec); print('design linear', auc_design_linear, 'cat', auc_nocust, 'lines only', auc_lines_cat_only, 'no lines', auc_design_no_lines, 'acct+lines', auc_acct_plus_lines, 'sens cat p', sens_wald.pvalue, np.exp(msens.params[['dairy','food']]).values)
feats = ['lead_time_days','n_lines','order_qty']
X = lambda df: np.column_stack([df[feats].values, df.order_placement_date.dt.dayofweek.values, df.customer_id.astype('category').cat.codes.values, (df.city.map({'Surat':0,'Ahmedabad':1,'Vadodara':2})).values])
names = feats+['weekday','customer','city']
gb = HistGradientBoostingClassifier(random_state=42, max_depth=4, max_iter=150, learning_rate=0.05, categorical_features=[len(feats), len(feats)+1, len(feats)+2]).fit(X(tr), tr.otif)
auc_gb = roc_auc_score(te.otif, gb.predict_proba(X(te))[:,1])
pi = permutation_importance(gb, X(te), te.otif, scoring='roc_auc', n_repeats=10, random_state=42)
imp = pd.DataFrame({'feature':names,'auc_drop':pi.importances_mean,'sd':pi.importances_std}).sort_values('auc_drop',ascending=False)
print(ft.round(4).to_string()); print(imp); print(auc_lr_tr, auc_lr_te, auc_base, auc_nocust, auc_gb, 'weekday wald p', w.pvalue)
F = ft.set_index('factor')
sig = ft[ft.significant].factor.tolist(); nsig = ft[~ft.significant].factor.tolist()
write('q07',
 answer=f"Lines per order is the one order-design factor that matters, and it is not monotone. Against a 1-line order, odds of OTIF are x{F.loc['2 lines vs 1','OR']:.2f} at 2 lines (CI {F.loc['2 lines vs 1','ci_lo']:.2f}-{F.loc['2 lines vs 1','ci_hi']:.2f}), x{F.loc['3 lines vs 1','OR']:.2f} at 3 and x{F.loc['4+ lines vs 1','OR']:.2f} at 4+ (CI {F.loc['4+ lines vs 1','ci_lo']:.2f}-{F.loc['4+ lines vs 1','ci_hi']:.2f}; Holm p {F.loc['4+ lines vs 1','p_holm']:.2g}); raw OTIF is {byl.set_index('lines_c').loc['1','OTIF']*100:.0f}% (1 line), {byl.set_index('lines_c').loc['2','OTIF']*100:.0f}% (2), {byl.set_index('lines_c').loc['3','OTIF']*100:.0f}% (3) and {byl.set_index('lines_c').loc['4+','OTIF']*100:.0f}% (4+). The decomposition shows why: more lines make an order more often on time (a single-line order is the least on-time group) but less often in full, so the two cancel across the range. OTIF falls only at 4+ lines, so a nudge to split is supported only for orders with 4+ lines (toward 2-3 lines), and splitting down to 1-line orders would move them into the least on-time group; it is an association, not a tested intervention. Order size per doubling (OR {F.loc['order qty (per doubling)','OR']:.2f}), lead time (OR {F.loc['lead_time_days (per +1 day)','OR']:.2f} per day, CI {F.loc['lead_time_days (per +1 day)','ci_lo']:.2f}-{F.loc['lead_time_days (per +1 day)','ci_hi']:.2f}), weekday (joint p={w.pvalue:.2f}) and city are not distinguishable from noise or tiny, so cut-off and lead-time changes are not supported. Category presence flags (has Dairy/Food) were dropped from the main model because they overlap with lines per order (orders with more lines are more likely to contain each category) and add nothing once lines are categorical (sensitivity joint p={sens_wald.pvalue:.2f}). Account identity matters far more than order design: August holdout AUC is {auc_lr_te:.3f} with account effects, {auc_base:.3f} with accounts alone and {auc_nocust:.3f} with order-design factors alone (0.5 = no skill); that design-only figure is low because lines per order pulls OT and IF in opposite directions (pooled linear-lines version {auc_design_linear:.3f}, lines-only categorical {auc_lines_cat_only:.3f}, design without lines {auc_design_no_lines:.3f}) and design factors do not carry the account-to-account spread.",
 key_numbers=[kn(f"OR {r.factor}",r.OR,'odds ratio') for r in ft.itertuples()]+[kn(f"p (Holm) {r.factor}",r.p_holm,'p') for r in ft.itertuples()]+
  [kn('Orders',len(o),'orders'),kn('Holdout AUC, logistic with account effects (train Mar-Jul, test Aug)',auc_lr_te,'AUC','Aug 2022 holdout'),kn('Train AUC (same model)',auc_lr_tr,'AUC','Mar-Jul'),kn('Holdout AUC, accounts only',auc_base,'AUC','Aug 2022 holdout'),kn('Holdout AUC, order-design factors only',auc_nocust,'AUC','Aug 2022 holdout'),kn('Holdout AUC, design-only with linear lines',auc_design_linear,'AUC','Aug 2022 holdout'),kn('Holdout AUC, lines categorical only',auc_lines_cat_only,'AUC','Aug 2022 holdout'),kn('Holdout AUC, design without lines',auc_design_no_lines,'AUC','Aug 2022 holdout'),kn('Holdout AUC, accounts + categorical lines',auc_acct_plus_lines,'AUC','Aug 2022 holdout'),kn('Sensitivity joint Wald p, has Dairy / has Food',sens_wald.pvalue,'p'),kn('Holdout AUC, gradient boosting',auc_gb,'AUC','Aug 2022 holdout'),kn('Joint weekday Wald p',w.pvalue,'p'),kn('Top permutation-importance feature',imp.iloc[0].feature,'name')],
 method="Order grain (n=31,729). Logistic regression of OTIF on lead time, lines per order, log2 order qty, categorical lines per order and placement weekday (Dairy/Food presence flags dropped; sensitivity model keeps them) with customer fixed effects (absorbs account differences, so cluster-robust SE by account; city enters via a separate model with chain FE because customer FE would absorb it). OR, 95% CI and p per factor; Holm adjustment across the tests (lines per order entered as categories 1, 2, 3, 4+, 1 = reference). Holdout: fit on Mar-Jul, score August (AUC). Lens: gradient boosting with permutation importance on the August holdout (10 repeats, seed 42).",
 assumptions=["Linear log-odds in log qty and lead time; lines per order is categorical (1,2,3,4+)","Weekday = placement weekday","Customer effects are fixed; account-clustered SE with 35 clusters"],
 caveats=["Lines per order and order qty are correlated (see tables); effects are partly shared","Association only; order design is not randomised","Category presence flags overlap with lines per order"],
 confidence={'level':'medium','reason':'Large sample but 35 clusters; effects of order design are small versus account effects'},
 decision_implication="Act first on the accounts (Q01/Q02). Nudge only orders with 4+ lines toward 2-3 lines, and not down to 1 line (1-line orders have the worst on-time). Do not spend effort on weekday or lead-time cut-offs.",
 rework_notes='Round-1 rework: lines per order now categorical (1,2,3,4+) with OT-only and IF-only decomposition; nudge restricted to 4+ lines; design-only AUC explained (opposing OT/IF effects, variants shown); Dairy/Food flags dropped from main model, kept as sensitivity.',
 tables={'otif_by_lines':byl.round(4).to_dict('records'),'ot_if_decomposition_lines':dec,'factors':ft.round(5).to_dict('records'),'permutation_importance':imp.round(5).to_dict('records'),'margeff_chain_model':ame.round(5).reset_index().to_dict('records')})
