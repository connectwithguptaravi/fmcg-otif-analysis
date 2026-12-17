import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, p, t, d = load()
assert l.category.isin(['Dairy','Food','Beverages']).all()
def agg(g):
    return g.agg(lines=('in_full','size'), lines_in_full=('in_full','sum'), units_ordered=('order_qty','sum'), units_delivered=('delivered_qty','sum'), units_short=('units_short','sum'), mean_fill_on_short=('fill_ratio', lambda x: x[x<1].mean()))
sku = agg(l.groupby(['product_id','product_name','category'])).reset_index()
sku['LIFR'] = sku.lines_in_full/sku.lines; sku['VOFR'] = sku.units_delivered/sku.units_ordered
sku['LIFR_lo'], sku['LIFR_hi'] = wilson(sku.lines_in_full, sku.lines)
sku['share_units_short'] = sku.units_short/sku.units_short.sum()
sku = sku.sort_values('units_short', ascending=False).reset_index(drop=True)
sku['cum_share'] = sku.share_units_short.cumsum()
cat = agg(l.groupby('category')).reset_index()
cat['LIFR'] = cat.lines_in_full/cat.lines; cat['VOFR'] = cat.units_delivered/cat.units_ordered; cat['share_units_short']=cat.units_short/cat.units_short.sum()
cat['LIFR_lo'], cat['LIFR_hi'] = wilson(cat.lines_in_full, cat.lines)
tot = dict(LIFR=l.in_full.mean(), VOFR=l.delivered_qty.sum()/l.order_qty.sum(), units_short=int(l.units_short.sum()))
recon = (sku.units_short.sum()==tot['units_short']) and (sku.lines.sum()==len(l)) and (cat.units_short.sum()==tot['units_short'])
# tests
ct = pd.crosstab(l.product_id, l.in_full); chi2, pv_sku, dof, _ = stats.chi2_contingency(ct)
V_sku = np.sqrt(chi2/(len(l)*(min(ct.shape)-1)))
ctc = pd.crosstab(l.category, l.in_full); chi2c, pv_cat, dofc, _ = stats.chi2_contingency(ctc); V_cat = np.sqrt(chi2c/(len(l)*(min(ctc.shape)-1)))
# fill ratio (all lines) Kruskal-Wallis; and on short lines only (depth)
kw_sku = stats.kruskal(*[x.fill_ratio.values for _,x in l.groupby('product_id')])
kw_cat = stats.kruskal(*[x.fill_ratio.values for _,x in l.groupby('category')])
sh = l[l.in_full==0]
kw_depth = stats.kruskal(*[x.fill_ratio.values for _,x in sh.groupby('product_id')])
# each SKU vs rest, BH
pv=[]
for pid in sku.product_id:
    a = l[l.product_id==pid]; b = l[l.product_id!=pid]
    tb = [[a.in_full.sum(), len(a)-a.in_full.sum()],[b.in_full.sum(), len(b)-b.in_full.sum()]]
    pv.append(stats.fisher_exact(tb)[1] if False else stats.chi2_contingency(tb, correction=False)[1])
sku['p_vs_rest']=pv; sku['p_bh']=bh(pv); sku['sig_diff_from_rest']=sku.p_bh<0.05
# 80% Pareto
k80 = int((sku.cum_share<0.8).sum()+1); k50 = int((sku.cum_share<0.5).sum()+1)
# spread
rng_l = (sku.LIFR.max()-sku.LIFR.min())*100

# --- REWORK: account-adjusted SKU test (customers differ in baseline LIFR and SKU mix)
import statsmodels.formula.api as smf
l['pid']=l.product_id.astype(str)
m0 = smf.logit('in_full ~ C(customer_id)', data=l).fit(disp=0)
m1 = smf.logit('in_full ~ C(customer_id) + C(pid)', data=l).fit(disp=0)
lr = 2*(m1.llf-m0.llf); df_lr = int(m1.df_model-m0.df_model); p_lr = stats.chi2.sf(lr, df_lr)
# Wald with order-clustered SEs (lines of one order are not independent), same 17 df
m1c = smf.logit('in_full ~ C(customer_id) + C(pid)', data=l).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(l.order_id)[0]})
pn = [n for n in m1c.params.index if n.startswith('C(pid)')]
R = np.zeros((len(pn), len(m1c.params)))
for i,n in enumerate(pn): R[i, list(m1c.params.index).index(n)] = 1
wt = m1c.wald_test(R, scalar=True); p_wald_order = float(wt.pvalue)
# account-adjusted per-SKU deviation from the average SKU (sum-coded), Holm across 18
m2 = smf.logit('in_full ~ C(customer_id) + C(pid, Sum)', data=l).fit(disp=0, cov_type='cluster', cov_kwds={'groups': pd.factorize(l.order_id)[0]})
pids = sorted(l.pid.unique()); kk = [n for n in m2.params.index if n.startswith('C(pid, Sum)')]
Rm = np.zeros((len(pids), len(m2.params)))
for j in range(len(pids)):
    for i,n in enumerate(kk):
        Rm[j, list(m2.params.index).index(n)] = (1 if i==j else 0) if j < len(kk) else -1
dev = Rm @ m2.params.values; dse = np.sqrt(np.einsum('ij,jk,ik->i', Rm, m2.cov_params().values, Rm))
adj = pd.DataFrame({'product_id': [int(x) for x in pids], 'dev_logodds': dev, 'OR_vs_avg_SKU': np.exp(dev), 'lo': np.exp(dev-1.96*dse), 'hi': np.exp(dev+1.96*dse), 'p': 2*stats.norm.sf(abs(dev/dse))})
adj['p_holm'] = holm(adj.p.values); n_adj_sig = int((adj.p_holm<0.05).sum())
sku = sku.merge(adj[['product_id','OR_vs_avg_SKU','lo','hi','p_holm']].rename(columns={'lo':'OR_lo','hi':'OR_hi','p_holm':'p_holm_acct_adj'}), on='product_id')
# volume vs rate: replace the tautological ordered-vs-short Spearman
sku['avg_line_qty'] = sku.units_ordered/sku.lines
sku['short_line_rate'] = 1-sku.LIFR
sku['units_short_per_100_lines'] = sku.units_short/sku.lines*100
sku['share_lines'] = sku.lines/sku.lines.sum()
rho_rate = stats.spearmanr(sku.share_lines, sku.share_units_short)  # kept only as a disclosed volume check
rho_q = stats.spearmanr(sku.avg_line_qty, sku.short_line_rate)
rho_q_short = stats.spearmanr(sku.avg_line_qty, sku.units_short_per_100_lines)
rho_rate_vs_ushort = stats.spearmanr(sku.short_line_rate, sku.units_short_per_100_lines)
print(sku[['product_name','category','lines','LIFR','VOFR','units_short','cum_share','p_bh']].to_string()); print(cat); print(pv_sku, V_sku, pv_cat, V_cat, kw_sku.pvalue, kw_depth.pvalue)
top3 = sku.head(3)
save('q04',

 answer=(f"Units short total {tot['units_short']:,} (network LIFR {tot['LIFR']*100:.1f}%, VOFR {tot['VOFR']*100:.1f}%). The top {k80} of 18 SKUs account for 80% of units short (top 3: {', '.join(top3.product_name)} = {top3.share_units_short.sum()*100:.0f}%), and units short mostly follow how much of each SKU is ordered. "
         f"SKU line-fill rates range {sku.LIFR.min()*100:.1f}-{sku.LIFR.max()*100:.1f}% (spread {rng_l:.1f}pp). The unadjusted chi-square is p={pv_sku:.2g}, but customers differ in baseline LIFR and SKU mix, so the correct test is account-adjusted: with account fixed effects the SKU effect is detectable (likelihood-ratio p={p_lr:.3f} on {df_lr} df; order-clustered Wald p={p_wald_order:.3f}). The spread is small (Cramer's V={V_sku:.3f}) and no single SKU is separable: {int(sku.sig_diff_from_rest.sum())} differ from the rest after BH (unadjusted) and {n_adj_sig} after Holm in the account-adjusted per-SKU contrasts, with overlapping CIs. Category differences: p={pv_cat:.2g}, V={V_cat:.3f}. "
         f"So the SKU range is not uniform in failure propensity, but it cannot be split into reliably good and bad SKUs; units short follow volume per line: lines are spread evenly across SKUs, but average line quantity differs ({sku.avg_line_qty.min():.0f}-{sku.avg_line_qty.max():.0f} units), and the unit shortfall rate (1-VOFR) is {(1-sku.VOFR).min()*100:.2f}-{(1-sku.VOFR).max()*100:.2f}% for every SKU (rank correlation of average line quantity with units short per 100 lines {rho_q_short.statistic:.2f}; with the short-line rate {rho_q.statistic:+.2f}). "
         f"Put safety stock/allocation in the Pareto order of units short."),
 key_numbers=[kn('Network LIFR',tot['LIFR'],'fraction'),kn('Network VOFR',tot['VOFR'],'fraction'),kn('Units short',tot['units_short'],'units'),kn('SKUs for 80% of units short',k80,'of 18 SKUs'),kn('Top-3 SKU share of units short',top3.share_units_short.sum(),'fraction'),
   kn('SKU LIFR min',sku.LIFR.min(),'fraction'),kn('SKU LIFR max',sku.LIFR.max(),'fraction'),kn('Chi-square p across SKUs (IF), unadjusted',pv_sku,'p'),kn('Account-FE LR test p, SKU (17 df)',p_lr,'p'),kn('Account-FE order-clustered Wald p, SKU (17 df)',p_wald_order,'p'),kn('SKUs separable after Holm, account-adjusted',n_adj_sig,'of 18 SKUs'),kn('Spearman avg line qty vs units short per 100 lines',rho_q_short.statistic,'rho'),kn('SKU unit shortfall rate (1-VOFR) min/max',[float((1-sku.VOFR).min()),float((1-sku.VOFR).max())],'fraction'),kn('Spearman avg line qty vs short-line rate',rho_q.statistic,'rho'),kn("Cramer's V SKU",V_sku,'effect size'),kn('Chi-square p across categories (IF)',pv_cat,'p'),kn("Cramer's V category",V_cat,'effect size'),kn('Kruskal-Wallis p of fill ratio across SKUs',kw_sku.pvalue,'p'),kn('Lines (n)',len(l),'lines')],
 method="Line grain grouped by SKU and category (category casing normalised in cleaning); LIFR = lines in full/lines (Wilson CI), VOFR = delivered/ordered units; SKUs ranked by units short with cumulative share. Tests: chi-square on in_full by SKU and by category with Cramer's V; Kruskal-Wallis on fill ratio (all lines, and short lines only); each SKU vs rest chi-square with BH correction; account-fixed-effect logit LR test (17 df) and order-clustered Wald for SKU, plus sum-coded per-SKU account-adjusted contrasts with Holm. The earlier Spearman of units ordered vs units short is dropped as near-tautological; volume is shown via average line quantity vs units short per 100 lines and the range of the unit shortfall rate (1-VOFR).",
 assumptions=["Unadjusted chi-square treats lines as independent; the headline test is account-FE with order-clustered SEs (35 account clusters are too few for an account-clustered Wald with 17 df, so LR and order-clustered Wald are reported)","Units short is the priority metric as requested; no cost weighting"],
 caveats=["Significance with 57k lines can flag tiny differences; effect sizes (V) are given","No stock/inventory data: safety-stock sizing is a priority ordering, not a quantity","Units mix pack sizes (250 vs 500) so unit counts are not equal in weight"],
 confidence={'level':'high','reason':'Reconciles to totals; large n; effect sizes reported alongside p-values.'},
 decision_implication="Allocate safety stock in the Pareto order of units short (this follows volume). The SKU spread is small and no SKU is individually distinguishable, so there is no evidence for dropping or phasing any SKU; for a new city stock the full 18-SKU range.",
 rework_notes='Added account-FE SKU test (LR p and order-clustered Wald, 17 df) alongside the unadjusted chi-square; headline restated from not significant to small but detectable spread with no individually separable SKU (Holm). Tautological Spearman of ordered vs short units replaced by avg line qty vs units short per 100 lines, avg line qty vs short-line rate, and the 1-VOFR range.',
 tables={'account_adjusted_sku_contrasts':adj.round(5).to_dict('records'),'sku_ranked':sku.round(5).to_dict('records'),'category':cat.round(5).to_dict('records'),'reconciles':recon})
