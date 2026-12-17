import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2
o, l, c, p, t, d = load()
N = len(o)
f = o[o.otif==0]
late = f.on_time==0; short = f.in_full==0
cat = np.where(late&~short,'late-only',np.where(~late&short,'short-only','both'))
split = pd.Series(cat).value_counts()
split_pct = (split/len(f)*100)
assert abs(split_pct.sum()-100) < 1e-9
# severity: days late among late orders (max_days_late) and late lines
late_o = o[o.on_time==0]
dl = late_o.max_days_late.value_counts(normalize=True).sort_index()
late_lines = l[l.on_time==0]; dl_l = late_lines.days_late.value_counts(normalize=True).sort_index()
mean_dl = late_o.max_days_late.mean()
# fill depth on short lines
sh = l[l.in_full==0]
fd = dict(n_short_lines=len(sh), median=sh.fill_ratio.median(), p10=sh.fill_ratio.quantile(.10), p25=sh.fill_ratio.quantile(.25), mean=sh.fill_ratio.mean(), share_under_95=(sh.fill_ratio<.95).mean(), share_under_80=(sh.fill_ratio<.8).mean())
# order-level independence of OT and IF
tab = pd.crosstab(o.on_time, o.in_full).reindex(index=[0,1],columns=[0,1])
T = Table2x2(tab.values[::-1,::-1])  # [[OT&IF, OT&notIF],[notOT&IF, notOT&notIF]]
OR = T.oddsratio; lo, hi = T.oddsratio_confint(); chi_p = stats.chi2_contingency(tab.values, correction=False)[1]
# within-account stratified OR (controls account heterogeneity)
strata = [pd.crosstab(x.on_time, x.in_full).reindex(index=[0,1],columns=[0,1],fill_value=0).values[::-1,::-1] for _,x in o.groupby('customer_id')]
st = StratifiedTable(strata); sor = st.oddsratio_pooled; slo, shi = st.oddsratio_pooled_confint()
phi = np.corrcoef(o.on_time, o.in_full)[0,1]
exp_both_ok = o.on_time.mean()*o.in_full.mean()
# line-level too
lt = pd.crosstab(l.on_time, l.in_full); lor = Table2x2(lt.values[::-1,::-1]).oddsratio
# levers: counterfactual OTIF if lateness eliminated / shortage eliminated
base = o.otif.mean(); fix_late = o.in_full.mean(); fix_short = o.on_time.mean()
# margin: share of failed orders involving each component
p_late_inv = late.mean(); p_short_inv = short.mean()
# CI for difference in "involvement" shares (paired -> McNemar-type on failed orders) via bootstrap by order
rng = np.random.default_rng(SEED); B=1000; diffs=[]
L = late.values.astype(int); S = short.values.astype(int)
for _ in range(B):
    i = rng.integers(0,len(L),len(L)); diffs.append(L[i].mean()-S[i].mean())
dci = np.percentile(diffs,[2.5,97.5])

# --- REWORK: account-cluster bootstrap of the lever margin (accounts are the independent unit)
fo = f.assign(late=late.astype(int), short=short.astype(int))
g = fo.groupby('customer_id')[['late','short']].agg(['sum','count']); acc_n = g[('late','count')].values
acc_late = g[('late','sum')].values; acc_short = g[('short','sum')].values
rng2 = np.random.default_rng(SEED); cd=[]
for _ in range(2000):
    i = rng2.integers(0,len(acc_n),len(acc_n)); cd.append((acc_late[i].sum()-acc_short[i].sum())/acc_n[i].sum())
cci = np.percentile(cd,[2.5,97.5]); cl_share_pos = float((np.array(cd)>0).mean())
# accounts where shortage leads
acc_lead_short = float(((acc_short-acc_late)>0).mean())
# --- REWORK: OT-IF odds ratio within strata of lines per order (1,2,3,4,5,6+), and account x lines-band
o['lb'] = o.n_lines.clip(upper=6)
def tab2(x): return pd.crosstab(x.on_time, x.in_full).reindex(index=[0,1],columns=[0,1],fill_value=0).values[::-1,::-1]
lstrata = {int(k): tab2(x) for k,x in o.groupby('lb')}
stl = StratifiedTable(list(lstrata.values())); lor_mh = stl.oddsratio_pooled; llo, lhi = stl.oddsratio_pooled_confint()
per_lb = {}
for k,x in o.groupby('lb'):
    tb = tab2(x); Tk = Table2x2(tb + 0.0)
    per_lb[int(k)] = dict(orders=len(x), OT=x.on_time.mean(), IF=x.in_full.mean(), OR=Tk.oddsratio, lo=Tk.oddsratio_confint()[0], hi=Tk.oddsratio_confint()[1])
o['lb3'] = o.n_lines.clip(upper=4)
st2 = [tab2(x) for _,x in o.groupby(['customer_id','lb3']) if (tab2(x).sum(1)>0).all() and (tab2(x).sum(0)>0).all()]
s2 = StratifiedTable(st2); aor = s2.oddsratio_pooled; alo, ahi = s2.oddsratio_pooled_confint()
corr_lines_ot = stats.spearmanr(o.n_lines, o.on_time).statistic; corr_lines_if = stats.spearmanr(o.n_lines, o.in_full).statistic
# uplift CIs (fix late vs fix short) on OTIF in pp, binomial
print(split, split_pct.round(2)); print(dl, fd, OR, (lo,hi), sor,(slo,shi), phi)
lever = 'lateness' if p_late_inv>p_short_inv else 'shortage'
save('q03',

 answer=(f"Of {len(f):,} failed orders ({len(f)/N*100:.1f}% of {N:,}), {split_pct.get('late-only',0):.1f}% are late-only, {split_pct.get('short-only',0):.1f}% short-only and {split_pct.get('both',0):.1f}% both (sum 100%). Shortage is involved in {p_short_inv*100:.1f}% of failures vs lateness {p_late_inv*100:.1f}%: on the point estimate shortage leads by {100*(p_short_inv-p_late_inv):.1f}pp, but the ranking is NOT robust across accounts (account-cluster bootstrap 95% CI for lateness minus shortage {cci[0]*100:+.1f} to {cci[1]*100:+.1f}pp, spans zero; shortage leads in {acc_lead_short*100:.0f}% of accounts; the earlier order-level CI of {dci[0]*100:.1f} to {dci[1]*100:.1f}pp treated orders as independent and was too narrow). Removing shortage alone would lift OTIF from {base*100:.1f}% to {fix_short*100:.1f}%, removing lateness alone to {fix_late*100:.1f}%. "
         f"Severity: late orders are {dl.get(1,0)*100:.0f}/{dl.get(2,0)*100:.0f}/{dl.get(3,0)*100:.0f}% +1/+2/+3 days; short lines are shallow (median fill {fd['median']*100:.0f}%, P10 {fd['p10']*100:.0f}%, {fd['share_under_95']*100:.0f}% of short lines below 95% fill). OT and IF are weakly negatively associated (pooled OR {OR:.2f}, 95% CI {lo:.2f}-{hi:.2f}), but this is a lines-per-order effect and not a process link: more lines per order raise the chance an order is short and lower the chance it is late (order OT {per_lb[1]['OT']*100:.0f}% at 1 line vs {per_lb[6]['OT']*100:.0f}% at 6+; IF {per_lb[1]['IF']*100:.0f}% vs {per_lb[6]['IF']*100:.0f}%). Within strata of lines per order alone the pooled OR flips to slightly above 1 ({lor_mh:.2f}, 95% CI {llo:.2f}-{lhi:.2f}); within account x lines-band strata {aor:.2f} ({alo:.2f}-{ahi:.2f}); account-only stratified OR {sor:.2f} ({slo:.2f}-{shi:.2f}). Once lines per order and account are held fixed, OT and IF show no association (OR about 1), so they behave as separate problems; root cause is inferred, not observed."),
 key_numbers=[kn('Failed orders',len(f),'orders'),kn('Late-only share of failures',split_pct.get('late-only',0),'%'),kn('Short-only share of failures',split_pct.get('short-only',0),'%'),kn('Both share of failures',split_pct.get('both',0),'%'),
  kn('Late orders +1 day / +2 / +3 (share of late orders)',[dl.get(1,0),dl.get(2,0),dl.get(3,0)],'fraction'),kn('Median fill ratio on short lines',fd['median'],'fraction'),kn('P10 fill ratio on short lines',fd['p10'],'fraction'),kn('Short lines (n)',fd['n_short_lines'],'lines'),
  kn('OT-IF odds ratio (order level)',OR,'ratio'),kn('OR 95% CI',[lo,hi],'ratio'),kn('Account-stratified pooled OR (MH)',sor,'ratio'),kn('MH OR 95% CI',[slo,shi],'ratio'),
  kn('OTIF if lateness removed',fix_late,'fraction'),kn('OTIF if shortage removed',fix_short,'fraction'),kn('Lateness-involvement minus shortage-involvement of failures',p_late_inv-p_short_inv,'fraction'),kn('Account-cluster bootstrap 95% CI of that margin',[cci[0],cci[1]],'fraction'),kn('Accounts where shortage involvement exceeds lateness',acc_lead_short,'fraction of 35 accounts'),kn('OR within lines-per-order strata (MH)',lor_mh,'ratio'),kn('OR within lines strata 95% CI',[llo,lhi],'ratio'),kn('OR within account x lines-band strata (MH)',aor,'ratio'),kn('OR account x lines 95% CI',[alo,ahi],'ratio')],
 method="Failed orders (OTIF=0) classified by order OT and IF flags. Days late from line days_late>0 (order = max). Fill depth = delivered/ordered on lines with in_full=0. Independence of OT and IF tested with 2x2 odds ratio (Woolf CI, chi-square) and Mantel-Haenszel pooled OR stratified by account. Lever margin = share of failures involving each failure type; CI by account-cluster bootstrap (2000 resamples of the 35 accounts, seed 42; order-level bootstrap kept only in tables for comparison). OR also computed within strata of lines per order (1..6+) and within account x lines-band strata (MH); counterfactuals set one flag to 1.",
 assumptions=["Counterfactual 'fix' assumes the other failure type unchanged and independent of the fix","Early deliveries (-1) count as on time per source flags"],
 caveats=["Root cause is inferred: no carrier, warehouse or stock data","OR below 1 is a lines-per-order composition effect (multi-line orders are more often short and less often late), not evidence the failures interact in the process; association, not causation","Order-level OT/IF aggregate over lines, so multi-line orders inflate both failure types"],
 confidence={'level':'high','reason':'Full-population classification; split sums to 100%; CIs tight. Lever ranking is not robust across accounts (cluster CI spans zero), so that part is low-confidence.'},
 decision_implication=f"Do not rank the levers on this evidence: shortage leads on the point estimate ({lever} is larger here) but the account-cluster CI spans zero, so split effort between supply/allocation and dispatch/transport; fixing only one failure type caps OTIF at {min(fix_late,fix_short)*100:.0f}-{max(fix_late,fix_short)*100:.0f}% (vs {base*100:.0f}% now).",
 rework_notes='Lever-margin CI now account-cluster bootstrap (spans zero; claim restated from statistically clear to point-estimate lead, ranking not robust). OR now also shown within strata of lines per order and account x lines-band; negative OT-IF link attributed to lines per order. Order-level bootstrap CI retained in tables only.',
 tables={'order_level_bootstrap_CI_too_narrow':[dci[0],dci[1]],'cluster_bootstrap_CI':[cci[0],cci[1]],'cluster_boot_share_positive_late_minus_short':cl_share_pos,'per_lines_stratum':per_lb,'spearman_lines_vs_OT_IF':[corr_lines_ot,corr_lines_if],'failure_split_pct':split_pct.to_dict(),'days_late_orders':dl.to_dict(),'days_late_lines':dl_l.to_dict(),'fill_depth':fd,'contingency_order_level':{'rows_OT0_OT1_cols_IF0_IF1':tab.values.tolist()},'line_level_OR':lor,'phi':phi,'expected_OTIF_if_independent':exp_both_ok,'observed_OTIF':base})
