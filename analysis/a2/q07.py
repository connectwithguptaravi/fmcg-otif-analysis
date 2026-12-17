import sys, os, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')
from common import *
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
o, l, c, p, t, d = load()
mix = l.assign(dairy=(l.category=='Dairy'), food=(l.category=='Food')).groupby('order_id')[['dairy','food']].mean()
o = o.join(mix, on='order_id')
o['fail'] = 1-o.otif; o['fail_ot']=1-o.on_time; o['fail_if']=1-o.in_full
o['log_qty'] = np.log(o.order_qty/100)   # per e-fold of 100 units; effect per doubling computed below
o['lead'] = o.lead_time_days
o['wd'] = pd.Categorical(o.order_placement_date.dt.day_name(), ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
o['multi'] = (o.n_lines>1).astype(int)
o['lb'] = o.n_lines.clip(upper=4)   # lines per order as categorical: 1,2,3,4+
print(o.wd.value_counts())
terms = "C(lead, Treatment(1)) + C(lb, Treatment(1)) + log_qty + dairy + food + C(wd, Treatment('Monday'))"
fits={}
res_tab=[]
def fit(y, data, fe):
    f = f"{y} ~ {terms} + {fe}"
    return smf.logit(f, data=data).fit(disp=0, cov_type='cluster', cov_kwds={'groups':data.customer_id})
# main: customer fixed effects (absorbs chain, city, account); city handled via chain-FE model
mod = fit('fail', o, 'C(customer_id)')
modc = fit('fail', o, "C(chain) + C(city, Treatment('Ahmedabad'))")
def extract(mod, names):
    out=[]
    for nm,lab in names:
        if nm not in mod.params: continue
        b,se=mod.params[nm],mod.bse[nm]; out.append(dict(factor=lab, OR=np.exp(b), lo=np.exp(b-1.96*se), hi=np.exp(b+1.96*se), p=mod.pvalues[nm]))
    return out
names=[("C(lead, Treatment(1))[T.2]","Lead time 2d vs 1d"),("C(lead, Treatment(1))[T.3]","Lead time 3d vs 1d"),("C(lb, Treatment(1))[T.2]","2 lines vs 1 line"),("C(lb, Treatment(1))[T.3]","3 lines vs 1 line"),("C(lb, Treatment(1))[T.4]","4+ lines vs 1 line"),("log_qty","Per e-fold (x2.72) order qty"),("dairy","Dairy share 0->1 (vs Beverages)"),("food","Food share 0->1 (vs Beverages)")]
names+= [(f"C(wd, Treatment('Monday'))[T.{d_}]", f"{d_} vs Monday") for d_ in ['Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']]
rows = extract(mod, names)
rows += extract(modc, [("C(city, Treatment('Ahmedabad'))[T.Surat]","City Surat vs Ahmedabad (chain FE model)"),("C(city, Treatment('Ahmedabad'))[T.Vadodara]","City Vadodara vs Ahmedabad (chain FE model)")])
T = pd.DataFrame(rows)
# multiple comparisons across the 14 factor-terms (BH)
T['p_bh']=bh(T.p); T['significant']=T.p_bh<0.05
# effect on probability (AME, pp) for the main numeric/categorical factors: marginal effect via prediction shift
base = mod.predict(o).mean()
def ame(change):
    d_=o.copy(); change(d_); return (mod.predict(d_).mean()-base)*100
ame_tab={'lead2':ame(lambda x: x.__setitem__('lead',2)),'lead3':ame(lambda x: x.__setitem__('lead',3)),'lines1':ame(lambda x: x.__setitem__('lb',1)),'lines2_vs_1':ame(lambda x: x.__setitem__('lb',2)),'lines3_vs_1':ame(lambda x: x.__setitem__('lb',3)),'lines4plus_vs_1':ame(lambda x: x.__setitem__('lb',4)),'qty_x2':ame(lambda x: x.__setitem__('log_qty',x.log_qty+np.log(2)))}
# secondary outcomes
sec={}
for y in ['fail_ot','fail_if']:
    m2=fit(y,o,'C(customer_id)'); sec[y]=extract(m2,names)
# AUC & last-month holdout: train Mar-Jul, test Aug (customer FE fit on train)
tr=o[o.order_placement_date<'2022-08-01']; te=o[o.order_placement_date>='2022-08-01']
mh = smf.logit(f"fail ~ {terms} + C(customer_id)", data=tr).fit(disp=0)
pt = mh.predict(te); auc_te=roc_auc_score(te.fail, pt); auc_tr=roc_auc_score(tr.fail, mh.predict(tr))
# customer-only baseline
mb = smf.logit("fail ~ C(customer_id)", data=tr).fit(disp=0); auc_base=roc_auc_score(te.fail, mb.predict(te))
# calibration brier-ish: mean predicted vs observed
cal=(pt.mean(), te.fail.mean())
# collinearity
ame_tab = {k:(v-ame_tab['lines1'] if k.startswith('lines') and k!='lines1' else v) for k,v in ame_tab.items()}
n4 = int((o.n_lines>=4).sum())
# raw and account-demeaned OT / IF / OTIF by lines band (pp)
for y in ['on_time','in_full','otif']:
    o['dm_'+y] = o[y]-o.groupby('customer_id')[y].transform('mean')
byl = o.groupby('lb').agg(orders=('otif','size'), OT=('on_time','mean'), IF=('in_full','mean'), OTIF=('otif','mean'), dm_OT=('dm_on_time','mean'), dm_IF=('dm_in_full','mean'), dm_OTIF=('dm_otif','mean'))
for ccol in ['OT','IF','OTIF','dm_OT','dm_IF','dm_OTIF']: byl[ccol]=byl[ccol]*100
print(byl.round(1))
X=o[['lead','n_lines','log_qty','dairy','food']].corr()
print(T.round(4).to_string()); print(ame_tab, auc_te, auc_tr, auc_base, cal); print(X.round(2))
# lines per order vs qty correlation
sig=T[T.significant].factor.tolist(); ns=T[~T.significant].factor.tolist()
L2=T[T.factor=='2 lines vs 1 line'].iloc[0]; L3=T[T.factor=='3 lines vs 1 line'].iloc[0]; L4=T[T.factor=='4+ lines vs 1 line'].iloc[0]; sec_if4=[r for r in sec['fail_if'] if r['factor']=='4+ lines vs 1 line'][0]; sec_ot4=[r for r in sec['fail_ot'] if r['factor']=='4+ lines vs 1 line'][0]; sec_if2=[r for r in sec['fail_if'] if r['factor']=='2 lines vs 1 line'][0]; sec_ot2=[r for r in sec['fail_ot'] if r['factor']=='2 lines vs 1 line'][0]; sec_if3=[r for r in sec['fail_if'] if r['factor']=='3 lines vs 1 line'][0]; sec_ot3=[r for r in sec['fail_ot'] if r['factor']=='3 lines vs 1 line'][0]; qty=T[T.factor=='Per e-fold (x2.72) order qty'].iloc[0]
ld3=T[T.factor=='Lead time 3d vs 1d'].iloc[0]; ld2=T[T.factor=='Lead time 2d vs 1d'].iloc[0]
save('q07',

 answer=(f"Unit = order (n={len(o):,}); logistic model of OTIF failure (OR>1 = higher failure odds) with account fixed effects and account-clustered SEs, lines per order entered as categories (1, 2, 3, 4+). Harm starts at 4+ lines, not before: vs 1-line orders, failure odds are x{L2.OR:.2f} for 2 lines (95% CI {L2.lo:.2f}-{L2.hi:.2f}, adj p={L2.p_bh:.2g}), x{L3.OR:.2f} for 3 lines (adj p={L3.p_bh:.2g}) and x{L4.OR:.2f} for 4+ lines ({L4.lo:.2f}-{L4.hi:.2f}, adj p={L4.p_bh:.2g}); average marginal effect vs 1 line: {ame_tab['lines2_vs_1']:+.1f}pp (2), {ame_tab['lines3_vs_1']:+.1f}pp (3), {ame_tab['lines4plus_vs_1']:+.1f}pp (4+). {n4:,} orders ({n4/len(o)*100:.1f}%) have 4+ lines. "
         f"The OTIF loss comes from different places by size: IF-only failure odds for 4+ vs 1 line x{sec_if4['OR']:.2f}, OT-only failure odds x{sec_ot4['OR']:.2f} (2 lines: IF x{sec_if2['OR']:.2f}, OT x{sec_ot2['OR']:.2f}); single-line orders are the least on time (OT {byl.loc[1,'OT']:.0f}% vs {byl.loc[4,'OT']:.0f}% for 4+), so splitting a 2-3-line order into single lines would cut IF failure but move it into the least on-time group: raw OTIF is {byl.loc[1,'OTIF']:.0f}% for 1 line vs {byl.loc[2,'OTIF']:.0f}% and {byl.loc[3,'OTIF']:.0f}% for 2 and 3 lines, and {byl.loc[4,'OTIF']:.0f}% for 4+ (account-demeaned {byl.loc[1,'dm_OTIF']:+.1f}, {byl.loc[2,'dm_OTIF']:+.1f}, {byl.loc[3,'dm_OTIF']:+.1f}, {byl.loc[4,'dm_OTIF']:+.1f}pp). "
         f"Lead time 3d vs 1d: OR {ld3.OR:.2f} (adj p={ld3.p_bh:.2g}); 2d vs 1d OR {ld2.OR:.2f} (adj p={ld2.p_bh:.2g}). Not significant after BH: weekday (all 6 contrasts), category mix and city, so lead-time, weekday or city policy is not supported ({len(ns)} of {len(T)} factor terms). For the same lines, bigger orders do slightly better (log-qty OR {qty.OR:.2f}, r with lines {X.loc['n_lines','log_qty']:.2f}). "
         f"Model discriminates modestly: AUC {auc_te:.3f} on held-out August (account-only baseline {auc_base:.3f}), so order design shifts risk but explains little of the failure."),
 key_numbers=[kn('Orders (n)',len(o),'orders'),kn('Accounts (clusters)',o.customer_id.nunique(),'accounts'),kn('OR failure, 2 lines vs 1',L2.OR,'odds ratio'),kn('OR failure, 3 lines vs 1',L3.OR,'odds ratio'),kn('OR failure, 4+ lines vs 1',L4.OR,'odds ratio'),kn('OR 4+ lines 95% CI',[L4.lo,L4.hi],'odds ratio'),kn('Orders with 4+ lines',n4,'orders'),kn('IF-only failure OR 4+ vs 1',sec_if4['OR'],'odds ratio'),kn('OT-only failure OR 4+ vs 1',sec_ot4['OR'],'odds ratio'),kn('Order OT, 1 line',byl.loc[1,'OT'],'%'),kn('Order OTIF by lines 1/2/3/4+',byl.OTIF.tolist(),'%'),kn('Account-demeaned OTIF by lines 1/2/3/4+',byl.dm_OTIF.tolist(),'pp'),kn('OR per e-fold order qty',qty.OR,'odds ratio'),kn('OR lead 3d vs 1d',ld3.OR,'odds ratio'),kn('OR lead 2d vs 1d',ld2.OR,'odds ratio'),
   kn('AME 4+ lines vs 1',ame_tab['lines4plus_vs_1'],'pp OTIF-failure probability'),kn('AME 2 lines vs 1',ame_tab['lines2_vs_1'],'pp'),kn('AME 3 lines vs 1',ame_tab['lines3_vs_1'],'pp'),kn('AME doubling order qty',ame_tab['qty_x2'],'pp'),kn('AME lead 3d (vs data as observed)',ame_tab['lead3'],'pp'),kn('Holdout AUC (Aug)',auc_te,'AUC','Aug 2022 holdout'),kn('Train AUC (Mar-Jul)',auc_tr,'AUC'),kn('Account-only baseline AUC (Aug)',auc_base,'AUC'),kn('Holdout orders',len(te),'orders')],
 method="Outcome OTIF failure per order. Logit with account fixed effects (absorbs chain, city, account) and cluster-robust (account) SEs; covariates lead time (categorical), lines per order (categorical 1/2/3/4+; the pooled linear term hid a non-monotone pattern), log order quantity, dairy/food line share (Beverages reference), placement weekday. City estimated in a separate chain-FE model because account FE absorb it. BH correction across 14 factor terms. Holdout: fit on Mar-Jul, score August, AUC vs account-only baseline. OT-only and IF-only failure models reported in tables.",
 assumptions=["Associations are conditional on account and the other factors; not causal","Linear effect of log-qty on log-odds; lines per order are categorical (4+ pooled)","Weekday refers to order placement day"],
 caveats=["Lines per order and order quantity are correlated (order size), so their separate effects are partly confounded; see correlation table","Category mix is share of lines, with only 3 categories","Effects are about order design but customers choose their orders: nudging is a hypothesis to test, not a proven lever","4+ lines pools 4, 5, 6+ line orders; the OT-IF trade-off by lines is a pattern, not a proven cause (mechanism unobserved)"],
 confidence={'level':'medium','reason':f"Large n and clustered SEs, but AUC {auc_te:.2f} shows weak predictive power and observational design."},
 decision_implication=f"Threshold: only orders with 4+ lines ({n4:,} orders, {n4/len(o)*100:.0f}%) carry higher OTIF-failure odds. Nudge customers on those orders only (split into 2-3-line orders, not single lines) and pilot it on a few accounts with OTIF measured, because splitting into single-line orders moves them into the least on-time group (OT {byl.loc[1,'OT']:.0f}%). Weekday/category/city/lead-time factors should not drive policy.",
 rework_notes='Lines per order now categorical (1,2,3,4+) with failure-coded ORs and AMEs vs 1 line; order count at stake (4+ lines) given; OT-only vs IF-only ORs by lines shown; OTIF by lines raw and account-demeaned added; splitting nudge restricted to 4+ line orders and qualified by the 1-line on-time problem.',
 tables={'by_lines':byl.reset_index().round(3).to_dict('records'),'factors':T.round(5).to_dict('records'),'ame_pp':ame_tab,'secondary_outcomes':sec,'factor_correlation':X.round(3).to_dict(),'calibration_pred_vs_obs_aug':cal})
