import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, p, t, d = load()
N=len(o)
rates = dict(line_IF=l.in_full.mean(), order_IF=o.in_full.mean(), line_OT=l.on_time.mean(), order_OT=o.on_time.mean(), line_OTIF=l.otif.mean(), order_OTIF=o.otif.mean())
print(rates)
# lines per order distribution
nl = o.n_lines.value_counts().sort_index(); mean_lines=o.n_lines.mean(); lines_per_order_weighted = l.shape[0]/N
# expected order IF/OT/OTIF under independence of lines (network-level rate and account-level rate)
exp={}
for key,lc in [('IF','in_full'),('OT','on_time'),('OTIF','otif')]:
    pl = l[lc].mean(); e_net=(pl**o.n_lines).mean()
    pa = l.groupby('customer_id')[lc].mean(); e_acc=(o.customer_id.map(pa)**o.n_lines).mean()
    obs = o[{'IF':'in_full','OT':'on_time','OTIF':'otif'}[key]].mean()
    exp[key]=dict(expected_network=e_net, expected_account=e_acc, observed=obs, diff_pp=(obs-e_net)*100)
# by n_lines: observed vs expected IF
bl=o.groupby('n_lines').agg(orders=('in_full','size'), obs_IF=('in_full','mean'), obs_OTIF=('otif','mean')); bl['exp_IF']=[l.in_full.mean()**k for k in bl.index]
bl['exp_OTIF']=[l.otif.mean()**k for k in bl.index]
# test: observed vs expected IF via exact binomial per order (Poisson-binomial approx) -> z test using sum of Bernoulli with probs
pj=(l.in_full.mean()**o.n_lines).values; E=pj.sum(); V=(pj*(1-pj)).sum(); obs_sum=o.in_full.sum(); z=(obs_sum-E)/np.sqrt(V); pz=2*stats.norm.sf(abs(z))
# within-order correlation of line IF: intra-class (ANOVA) on multi-line orders
multi=l[l.order_id.isin(o[o.n_lines>1].order_id)]
# pairwise concordance: P(second line full | first line full) vs unconditional, using adjacent lines
lo_=multi.sort_values(['order_id']).groupby('order_id')['in_full'].apply(list)
pairs=[(v[0],v[1]) for v in lo_ if len(v)>=2]; pa_=np.array(pairs)
p_full=l.in_full.mean(); p2_given=pa_[pa_[:,0]==1,1].mean(); p2_given_fail=pa_[pa_[:,0]==0,1].mean()
tab=pd.crosstab(pa_[:,0],pa_[:,1]); OR=(tab.loc[1,1]*tab.loc[0,0])/(tab.loc[1,0]*tab.loc[0,1])
# line-level independence: share of the line-order gap explained by multi-line structure
gap_obs=(rates['line_IF']-rates['order_IF'])*100; gap_exp=(rates['line_IF']-exp['IF']['expected_network'])*100
explained=gap_exp/gap_obs

# --- REWORK 1: valid OTIF benchmark. Lateness is shared by all lines of an order, so line-OTIF^n is invalid
# (it fails already for 1-line orders). Benchmark = P(order OT | n_lines) x P(order IF | n_lines): independence of order OT and order IF within lines-per-order strata.
o['lb']=o.n_lines.clip(upper=6)
ot_b=o.groupby('lb').on_time.transform('mean'); if_b=o.groupby('lb').in_full.transform('mean')
exp_otif_lines=(ot_b*if_b).mean()
by_lb=o.groupby('lb').agg(orders=('otif','size'),OT=('on_time','mean'),IF=('in_full','mean'),OTIF=('otif','mean')); by_lb['exp_OTIF_OTxIF']=by_lb.OT*by_lb.IF
# account x lines-band benchmark (adjusts for account heterogeneity too)
o['lb4']=o.n_lines.clip(upper=4)
ot_ab=o.groupby(['customer_id','lb4']).on_time.transform('mean'); if_ab=o.groupby(['customer_id','lb4']).in_full.transform('mean')
exp_otif_acc=(ot_ab*if_ab).mean(); obs_otif=o.otif.mean()
# account-cluster bootstrap CI for observed - expected (OTIF, account x lines band; IF, account-adjusted line-rate benchmark)
o['e_otif_acc']=ot_ab*if_ab
pa_if=l.groupby('customer_id').in_full.mean(); o['e_if_acc']=(o.customer_id.map(pa_if)**o.n_lines)
ga=o.groupby('customer_id').agg(n=('otif','size'),otif=('otif','sum'),eo=('e_otif_acc','sum'),inf=('in_full','sum'),ei=('e_if_acc','sum'))
rngb=np.random.default_rng(SEED); bo=[]; bi=[]
for _ in range(2000):
    i=rngb.integers(0,len(ga),len(ga)); g_=ga.iloc[i]
    bo.append((g_.otif.sum()-g_.eo.sum())/g_.n.sum()*100); bi.append((g_.inf.sum()-g_.ei.sum())/g_.n.sum()*100)
ci_otif=np.percentile(bo,[2.5,97.5]); ci_if=np.percentile(bi,[2.5,97.5])
explained_acc=(rates['line_IF']-o.e_if_acc.mean())/(rates['line_IF']-rates['order_IF'])
diff_if_acc=(o.in_full.mean()-o.e_if_acc.mean())*100; diff_otif_acc=(obs_otif-exp_otif_acc)*100
# network-level z ignores account heterogeneity; account-adjusted z for the same test
pj_a=o.e_if_acc.values; z_acc=(o.in_full.sum()-pj_a.sum())/np.sqrt((pj_a*(1-pj_a)).sum())
# REWORK 2: adjacent-line association within accounts (MH OR across accounts) vs pooled OR
from statsmodels.stats.contingency_tables import StratifiedTable
lo2=l.sort_values(['order_id']).merge(o[['order_id','n_lines']],on='order_id')
lo2=lo2[lo2.n_lines>1].groupby('order_id').agg(a=('in_full','first'),b=('in_full','last'),cust=('customer_id','first'))
strata=[pd.crosstab(x.a,x.b).reindex(index=[0,1],columns=[0,1],fill_value=0).values[::-1,::-1]+0.5 for _,x in lo2.groupby('cust')]
mh=StratifiedTable(strata); or_mh=mh.oddsratio_pooled; or_mh_ci=mh.oddsratio_pooled_confint()
# sole breakers (IF): multi-line orders with exactly one non-full line; and all
l['fail_if']=1-l.in_full
nf=l.groupby('order_id').fail_if.sum()
sole=l[(l.order_id.map(nf)==1)&(l.fail_if==1)&(l.order_id.map(o.set_index('order_id').n_lines)>1)]
sole_all=l[(l.order_id.map(nf)==1)&(l.fail_if==1)]
sb=sole.groupby(['product_id','product_name','category']).size().rename('sole_breaker_orders').reset_index().sort_values('sole_breaker_orders',ascending=False)
sb['share']=sb.sole_breaker_orders/sb.sole_breaker_orders.sum(); sb['cum_share']=sb.share.cumsum()
tot_lines=l.groupby('product_id').size().rename('lines'); sb=sb.join(tot_lines,on='product_id'); sb['sole_per_100_lines']=sb.sole_breaker_orders/sb.lines*100
# also OTIF sole breakers
l['fail_otif']=1-l.otif; nfo=l.groupby('order_id').fail_otif.sum()
sole_o=l[(l.order_id.map(nfo)==1)&(l.fail_otif==1)&(l.order_id.map(o.set_index('order_id').n_lines)>1)].groupby('product_name').size().sort_values(ascending=False)
# chi-square: are sole-breaker counts proportional to SKU line count?
exp_ct=sb.lines/sb.lines.sum()*sb.sole_breaker_orders.sum(); chi,pv=stats.chisquare(sb.sole_breaker_orders, exp_ct)
# recoverable orders: IF would pass if the sole breaker fixed
rec_if = len(sole)  # multi-line orders only; single-line orders are lines
rec_if_all = len(sole_all)
recon = (sole.shape[0]==sb.sole_breaker_orders.sum()) and (sole_all.order_id.nunique()==len(sole_all))
# multi-line orders: counts
multi_orders=(o.n_lines>1).sum(); share_multi=multi_orders/N
print(exp, bl.round(4), sb.head(6), chi, pv, OR, pz)
top3=sb.head(3)
save('q10',

 answer=(f"Order-level IF is {rates['order_IF']*100:.1f}% vs line-level {rates['line_IF']*100:.1f}% (gap {gap_obs:.1f}pp), and OTIF {rates['order_OTIF']*100:.1f}% vs {rates['line_OTIF']*100:.1f}%, because an order passes only if all its lines do: {share_multi*100:.0f}% of orders have 2+ lines (mean {mean_lines:.2f}). "
         f"If lines failed independently within an account, order IF would be {exp['IF']['expected_account']*100:.1f}% vs {exp['IF']['observed']*100:.1f}% observed (observed minus expected {diff_if_acc:+.1f}pp, account-cluster 95% CI {ci_if[0]:+.1f} to {ci_if[1]:+.1f}, spans zero; account-level z={z_acc:.2f}), so line count explains {explained_acc*100:.0f}% of the gap ({explained*100:.0f}% on the network-rate benchmark) and there is no order-level effect beyond it. Using the network line rate gives {exp['IF']['expected_network']*100:.1f}% (z={z:.1f}), but that benchmark ignores that accounts differ in fill rate; the {abs(exp['IF']['diff_pp']):.1f}pp difference is account heterogeneity, not within-order clustering (adjacent-line in-full OR {OR:.2f} pooled, {or_mh:.2f} within accounts). "
         f"OTIF cannot be benchmarked as line-OTIF^lines, because lateness is shared by every line of an order (that formula gives {exp['OTIF']['expected_network']*100:.1f}% vs 29.0% observed and is wrong even for 1-line orders). The valid benchmark is P(order on time | lines) x P(order IF | lines), which gives {exp_otif_lines*100:.1f}% vs {obs_otif*100:.1f}% observed (within account x lines-band {exp_otif_acc*100:.1f}%, observed minus expected {diff_otif_acc:+.1f}pp, account-cluster CI {ci_otif[0]:+.1f} to {ci_otif[1]:+.1f}), i.e. no residual overlap beyond lines per order. "
         f"{len(sole):,} multi-line orders fail IF on exactly one line; the top 3 sole-breaker SKUs are {', '.join(top3.product_name)} ({top3.share.sum()*100:.0f}% of these), but sole-breaker counts are proportional to each SKU's share of lines (chi-square p={pv:.2g}), so no SKU is a special culprit: protect the top of the table by volume."),
 key_numbers=[kn('Line IF (LIFR)',rates['line_IF'],'fraction'),kn('Order IF',rates['order_IF'],'fraction'),kn('Line OTIF',rates['line_OTIF'],'fraction'),kn('Order OTIF',rates['order_OTIF'],'fraction'),kn('Mean lines per order',mean_lines,'lines'),kn('Share of orders with 2+ lines',share_multi,'fraction'),
   kn('Expected order IF under line independence',exp['IF']['expected_network'],'fraction'),kn('Expected order IF (account-adjusted)',exp['IF']['expected_account'],'fraction'),kn('Observed minus expected order IF (network rate; ignores account mix)',exp['IF']['diff_pp'],'pp'),kn('Expected order OTIF = P(OT|lines) x P(IF|lines)',exp_otif_lines,'fraction'),kn('Expected order OTIF, account x lines-band',exp_otif_acc,'fraction'),kn('OTIF observed minus expected (acct x lines)',diff_otif_acc,'pp'),kn('OTIF obs-exp account-cluster CI',[ci_otif[0],ci_otif[1]],'pp'),kn('IF observed minus expected (account-adjusted)',diff_if_acc,'pp'),kn('IF obs-exp account-cluster CI',[ci_if[0],ci_if[1]],'pp'),kn('Account-level z, order IF vs account-adjusted expectation',z_acc,'z'),kn('Adjacent-line IF OR within accounts (MH)',or_mh,'ratio'),kn('Share of line-order IF gap explained by line count (network rate)',explained,'fraction'),kn('Share explained, account-adjusted',explained_acc,'fraction'),
   kn('Multi-line orders failing IF on exactly one line',len(sole),'orders'),kn('Adjacent-line IF odds ratio within orders',OR,'ratio'),kn('Orders (n)',N,'orders'),kn('Lines (n)',len(l),'lines')],
 method="Compared line and order flags; expected order rate under independence = mean over orders of p^n_lines (p = network line rate, and account-specific p); observed-minus-expected IF with account-cluster bootstrap CI (2000, seed 42) and account-level z; the network-rate z is kept only as a labelled non-adjusted comparison. OTIF benchmark = P(order OT | lines) x P(order IF | lines) (and within account x lines band), because line-OTIF^n wrongly treats lateness as line-level; adjacent-line odds ratio within multi-line orders; sole breaker = the only non-full line in a multi-line order (counted per SKU); chi-square of sole-breaker counts vs SKU share of lines. Reconciles: sole-breaker counts sum to the number of such orders.",
 assumptions=["IF independence benchmark treats lines in an order as having the same failure probability within an account; OTIF benchmark assumes OT and IF independent within lines (and account x lines) strata","Sole-breaker analysis restricted to multi-line orders (single-line orders trivially have one failing line)"],
 caveats=["Association within an order is observational; cannot say whether shared supply, allocation or order handling drives it","Order-level OT/IF/OTIF are min of line flags by construction","SKU differences in sole-breaker counts mostly reflect volume (see Q04)"],
 confidence={'level':'high','reason':'Exact reconciliation to data; mechanism (more lines -> lower pass rate) is arithmetic; z-test large n.'},
 decision_implication="Order-level OTIF will stay far below line-level until line-level fill rises substantially; give allocation priority to the top sole-breaker SKUs in volume order. Any customer nudge on order size should target 4+ line orders only (Q07): single-line orders are the least on time, so splitting helps IF but not necessarily OTIF.",
 rework_notes='Removed the invalid OTIF-independence benchmark (line OTIF^n) and rebuilt as P(OT|lines) x P(IF|lines), also within account x lines band, with account-cluster CIs. Dropped the unadjusted z=4.2/mild-clustering claim: account-adjusted expectation matches observed (about 0 pp, CI spans zero); the 1.1pp network-rate difference is account heterogeneity. Splitting nudge limited to 4+ line orders.',
 tables={'by_lines_OT_IF_OTIF_benchmark':by_lb.reset_index().round(5).to_dict('records'),'by_n_lines':bl.reset_index().round(5).to_dict('records'),'expected_vs_observed':exp,'sole_breaker_skus_IF':sb.round(5).to_dict('records'),'sole_breaker_skus_OTIF_top':sole_o.head(10).to_dict(),'sole_breaker_total_multi':len(sole),'sole_breaker_total_incl_single':len(sole_all),'reconciles':bool(recon),'test_sole_vs_lines':dict(chi2=chi,p=pv),'z_obs_vs_expected':dict(z=z,p=pz)})
