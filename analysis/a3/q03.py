import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2
o, l, c, p, t, d = load()
N = len(o); f = o[o.otif==0]; nf = len(f)
late_only = ((f.on_time==0)&(f.in_full==1)).sum(); short_only = ((f.on_time==1)&(f.in_full==0)).sum(); both = ((f.on_time==0)&(f.in_full==0)).sum()
assert late_only+short_only+both == nf
sh = {k: v/nf for k,v in dict(late_only=late_only, short_only=short_only, both=both).items()}
# days late on late lines
ll = l[l.days_late>0]; dl = ll.days_late.value_counts(normalize=True).sort_index()
# order-level max days late for late orders
lo_ = o[o.on_time==0].max_days_late.value_counts(normalize=True).sort_index()
# fill depth on short lines
sl = l[l.in_full==0]; fr = sl.fill_ratio
fill = dict(n_short_lines=len(sl), median=fr.median(), p10=fr.quantile(.1), p25=fr.quantile(.25), p90=fr.quantile(.9), mean=fr.mean(), share_below_95=(fr<0.95).mean(), share_below_50=(fr<0.5).mean())
# independence OT vs IF: order-level 2x2, OR with CI; stratified by account (MH) and logistic w/ cluster-robust SE
tab = pd.crosstab(o.on_time, o.in_full).reindex(index=[0,1], columns=[0,1]).values  # rows OT, cols IF
t2 = Table2x2(tab[::-1, ::-1])  # [[OT&IF, OT&notIF],[notOT&IF, notOT&notIF]]
OR = t2.oddsratio; OR_ci = t2.oddsratio_confint()
chi = stats.chi2_contingency(tab, correction=False)
strata = [pd.crosstab(g.on_time, g.in_full).reindex(index=[0,1], columns=[0,1], fill_value=0).values[::-1, ::-1] for _, g in o.groupby('customer_id')]
st = StratifiedTable(strata)
m = sm.Logit(o.in_full, sm.add_constant(o[['on_time']])).fit(disp=0, cov_type='cluster', cov_kwds={'groups': o.customer_id})
or_cl = np.exp(m.params['on_time']); or_cl_ci = np.exp(m.conf_int().loc['on_time'].values)
# per-account OR spread
acc_or = [Table2x2(s+0.5).oddsratio for s in strata]
# levers
ot, inf = o.on_time.mean(), o.in_full.mean(); otif = o.otif.mean()
gain_fix_late = inf - otif; gain_fix_short = ot - otif
rng = np.random.default_rng(42); a_ot, a_if, a_o = o.on_time.values, o.in_full.values, o.otif.values
diffs = []
for _ in range(1000):
    i = rng.integers(0, N, N); diffs.append((a_ot[i].mean() - a_o[i].mean()) - (a_if[i].mean() - a_o[i].mean()))
dci_order = np.percentile(diffs, [2.5, 97.5])
# account-cluster bootstrap (resample the 35 accounts with replacement): correct unit for the margin
ag = o.groupby('customer_id').agg(n=('otif','size'), ot=('on_time','sum'), inf=('in_full','sum'), otif=('otif','sum'))
A = ag.values.astype(float); na = len(ag); dc = []
for _ in range(5000):
    s_ = A[rng.integers(0, na, na)].sum(0); dc.append((s_[1]-s_[3])/s_[0]-(s_[2]-s_[3])/s_[0])
dci = np.percentile(dc, [2.5, 97.5]); margin_pt = gain_fix_short-gain_fix_late
margin_spans_zero = bool(dci[0] <= 0 <= dci[1])
# OR stratified by lines per order (1..5, 6+) and by account x lines-band
o['lb'] = o.n_lines.clip(upper=6)
def strata_of(keys):
    out = []
    for _, g in o.groupby(keys):
        x = pd.crosstab(g.on_time, g.in_full).reindex(index=[0,1], columns=[0,1], fill_value=0).values[::-1, ::-1]
        if (x.sum(1) > 0).all() and (x.sum(0) > 0).all(): out.append(x)
    return out
st_l = StratifiedTable(strata_of('lb')); st_al = StratifiedTable(strata_of(['customer_id','lb']))
or_l, or_l_ci = st_l.oddsratio_pooled, st_l.oddsratio_pooled_confint(); or_al, or_al_ci = st_al.oddsratio_pooled, st_al.oddsratio_pooled_confint()
or_by_lines = {int(k): float(Table2x2(pd.crosstab(g.on_time, g.in_full).reindex(index=[0,1], columns=[0,1], fill_value=0).values[::-1, ::-1]+0.5).oddsratio) for k, g in o.groupby('lb')}
print('lines-strata OR', or_l, or_l_ci, 'acct x lines', or_al, or_al_ci, or_by_lines)
# line level lever too
print(sh, fill, OR, OR_ci, st.oddsratio_pooled, gain_fix_late, gain_fix_short, dci, dci_order)
# if independent, expected joint
exp_joint = ot*inf
write('q03',
 answer=f"Of {nf:,} failed orders, {sh['late_only']*100:.1f}% were late-only, {sh['short_only']*100:.1f}% short-only and {sh['both']*100:.1f}% both late and short. Making every order in full would lift OTIF from {otif*100:.1f}% to {ot*100:.1f}% (+{gain_fix_short*100:.1f}pp); removing lateness alone gets {inf*100:.1f}% (+{gain_fix_late*100:.1f}pp). The {margin_pt*100:.1f}pp margin in favour of shortage has an account-cluster 95% CI of {dci[0]*100:.1f} to {dci[1]*100:.1f}pp, which {'spans zero' if margin_spans_zero else 'excludes zero'}, so the data do not separate the two levers (an order-level bootstrap gives a narrower {dci_order[0]*100:.1f} to {dci_order[1]*100:.1f} but treats orders of one account as independent); fund both and do not make a one-sided call. Lateness is mostly +1 day ({dl.get(1,0)*100:.0f}% of late lines) and short lines are shallow (median fill {fill['median']*100:.0f}%, P10 {fill['p10']*100:.0f}%). OT and IF look negatively linked in the crude table (odds ratio {OR:.2f}, 95% CI {OR_ci[0]:.2f}-{OR_ci[1]:.2f}; {st.oddsratio_pooled:.2f} within accounts), but this is lines per order and account mix: within lines-per-order strata the OR is {or_l:.2f} ({or_l_ci[0]:.2f}-{or_l_ci[1]:.2f}) and within account x lines strata {or_al:.2f} ({or_al_ci[0]:.2f}-{or_al_ci[1]:.2f}), {'i.e. no residual link' if or_al_ci[0]<=1<=or_al_ci[1] else 'a small residual link'}. Mechanism is not observed (inferred only).",
 key_numbers=[kn('Failed orders',nf,'orders'),kn('Late-only share of failures',sh['late_only']*100,'%'),kn('Short-only share of failures',sh['short_only']*100,'%'),kn('Both late and short share',sh['both']*100,'%'),
  kn('Late lines at +1 day',dl.get(1,0)*100,'% of late lines'),kn('Late lines at +2 days',dl.get(2,0)*100,'% of late lines'),kn('Late lines at +3 days',dl.get(3,0)*100,'% of late lines'),
  kn('Median fill ratio on short lines',fill['median']*100,'%'),kn('P10 fill ratio on short lines',fill['p10']*100,'%'),kn('Short lines',fill['n_short_lines'],'lines'),
  kn('OTIF gain if all orders in full',gain_fix_short*100,'pp'),kn('OTIF gain if all orders on time',gain_fix_late*100,'pp'),kn('Lever margin (shortage minus lateness) 95% CI low',dci[0]*100,'pp'),kn('Lever margin 95% CI high',dci[1]*100,'pp'),
  kn('Odds ratio OT vs IF (order level)',OR,'ratio'),kn('OR 95% CI low',OR_ci[0],'ratio'),kn('OR 95% CI high',OR_ci[1],'ratio'),kn('Account-stratified (Mantel-Haenszel) OR',st.oddsratio_pooled,'ratio'),kn('Lines-strata (1..5,6+) Mantel-Haenszel OR',or_l,'ratio'),kn('Lines-strata MH OR CI low',or_l_ci[0],'ratio'),kn('Lines-strata MH OR CI high',or_l_ci[1],'ratio'),kn('Account x lines strata MH OR',or_al,'ratio'),kn('Lever margin, order-bootstrap CI low (too narrow)',dci_order[0]*100,'pp'),kn('Lever margin, order-bootstrap CI high (too narrow)',dci_order[1]*100,'pp'),kn('Lever margin point estimate',margin_pt*100,'pp'),kn('Observed OT&IF share',otif*100,'%'),kn('Expected under independence',exp_joint*100,'%')],
 method="Failed orders partitioned by order OT and IF flags. Days late from line-level days_late>0; fill depth = delivered/ordered on lines with a shortage. Independence: 2x2 order-level table, Woolf odds ratio and CI, chi-square, Mantel-Haenszel OR stratified by account, and logistic regression with account-clustered SE. Lever sizes are counterfactual ceilings: OTIF if every order were in full (= OT rate) vs if every order were on time (= IF rate); margin CI by account-cluster bootstrap (35 accounts resampled, 5000 draws, seed 42; order bootstrap shown only for comparison). OR also Mantel-Haenszel stratified by lines per order (1-5, 6+) and by account x lines band.",
 assumptions=["Counterfactual assumes fixing one dimension leaves the other unchanged","Order-level flags are independent trials for the Woolf CI"],
 caveats=["Root cause (dispatch/transport vs supply) is inferred from patterns; no warehouse, carrier or stock data","Margin CI is account-clustered with only 35 accounts, so it is itself approximate","Lever margin spans zero: shortage vs lateness ranking is not established"],
 confidence={'level':'medium','reason':'Shares and OR are precise, but the lever ranking rests on a counterfactual and root cause is not observed'},
 decision_implication="Split spend across supply/allocation and dispatch; the data do not support tilting to either. Shortage is the larger point estimate only.",
 tables={'failure_split':{'late_only':late_only,'short_only':short_only,'both':both},'days_late_lines_share':{int(k):v for k,v in dl.items()},'days_late_orders_share':{int(k):v for k,v in lo_.items()},'fill_depth':fill,'chi2':{'stat':chi[0],'p':chi[1]},'cluster_logit_OR':{'or':or_cl,'ci':or_cl_ci},'account_OR_range':[min(acc_or),max(acc_or)],'OR_by_lines_band':or_by_lines}, rework_notes='Round-1 rework: lever-margin CI now account-cluster bootstrap (spans zero if so) and claim softened from real/tilt to supply to no separable lever; OR re-estimated stratified by lines per order (and account x lines).')
