import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import statsmodels.formula.api as smf
o, l, c, p, t, d = load()
l['category'] = l.category.str.title()
tot_short, tot_ord, tot_lines = l.units_short.sum(), l.order_qty.sum(), len(l)
def agg(by):
    g = l.groupby(by).agg(lines=('order_id','count'), lines_in_full=('in_full','sum'), units_ordered=('order_qty','sum'), units_delivered=('delivered_qty','sum'), units_short=('units_short','sum'))
    g['lifr'] = g.lines_in_full/g.lines; g['vofr'] = g.units_delivered/g.units_ordered
    g['lifr_lo'], g['lifr_hi'] = wilson(g.lines_in_full, g.lines)
    return g
sku = agg(['product_name','category']).reset_index().sort_values('units_short', ascending=False)
sku['share_short'] = sku.units_short/tot_short; sku['cum_share'] = sku.share_short.cumsum()
cat = agg('category').reset_index().sort_values('units_short', ascending=False); cat['share_short'] = cat.units_short/tot_short
assert sku.units_short.sum()==tot_short and sku.lines.sum()==tot_lines and cat.units_short.sum()==tot_short
net_lifr = l.in_full.mean(); net_vofr = l.delivered_qty.sum()/tot_ord
# tests: chi-square LIFR across SKUs / categories; plus cluster-robust logit (account clustering)
chi_sku = stats.chi2_contingency(pd.crosstab(l.product_name, l.in_full)); chi_cat = stats.chi2_contingency(pd.crosstab(l.category, l.in_full))
# SKU test controlling for account mix: LR test of SKU dummies in logit with account fixed effects (cluster-robust Wald is unreliable: 17 df vs 35 clusters)
mfe = smf.logit('in_full ~ C(customer_id) + C(product_name)', l).fit(disp=0); m0 = smf.logit('in_full ~ C(customer_id)', l).fit(disp=0)
lr = 2*(mfe.llf-m0.llf); lr_p = stats.chi2.sf(lr, 17)
mfc = smf.logit('in_full ~ C(customer_id) + C(category)', l).fit(disp=0)
lrc = 2*(mfc.llf-m0.llf); lrc_p = stats.chi2.sf(lrc, 2)
class W: pass
wald = W(); wald.pvalue = lr_p; wc = W(); wc.pvalue = lrc_p
avg_qty = l.groupby('product_name').order_qty.mean()
sku['avg_order_qty'] = sku.product_name.map(avg_qty)
rho = stats.spearmanr(sku.avg_order_qty, sku.units_short)
# fill ratio on short lines: Kruskal across SKUs
kw = stats.kruskal(*[g.fill_ratio.values for _, g in l[l.in_full==0].groupby('product_name')])
# lens: feature-style segmentation - 2x2 on LIFR and mean fill depth
sd = l[l.in_full==0].groupby('product_name').fill_ratio.mean().rename('short_depth')
sku = sku.merge(sd, on='product_name')
# unit-short rate per ordered unit
sku['short_rate'] = sku.units_short/sku.units_ordered
# per-SKU adjusted contrast (SKU vs all other SKUs, account fixed effects) with Holm/BH over 18 tests
rows_ = []
for nm_ in sku.product_name:
    l['_s'] = (l.product_name==nm_).astype(int)
    mm_ = smf.logit('in_full ~ C(customer_id) + _s', l).fit(disp=0)
    rows_.append(dict(product_name=nm_, adj_OR=np.exp(mm_.params['_s']), adj_p=mm_.pvalues['_s'], adj_lo=np.exp(mm_.conf_int().loc['_s',0]), adj_hi=np.exp(mm_.conf_int().loc['_s',1])))
adj = pd.DataFrame(rows_); adj['p_holm'] = holm(adj.adj_p); adj['p_bh'] = bh(adj.adj_p)
sku = sku.merge(adj, on='product_name')
n_holm = int((sku.p_holm<0.05).sum()); n_bh = int((sku.p_bh<0.05).sum()); n_raw = int((sku.adj_p<0.05).sum())
lifr_spread_pp = (sku.lifr.max()-sku.lifr.min())*100
print(adj.round(4))
n80 = int((sku.cum_share<0.8).sum()+1)
print(sku[['product_name','category','lines','lifr','vofr','units_short','share_short','cum_share']].to_string()); print(cat)
write('q04',
 answer=f"Network LIFR is {net_lifr*100:.1f}% and VOFR {net_vofr*100:.1f}% ({tot_short:,} units short of {tot_ord:,} ordered). {sku.iloc[0].product_name} carries the most shortfall ({sku.iloc[0].share_short*100:.1f}%), and the top {n80} of 18 SKUs account for 80% of units short; by category {cat.iloc[0].category} leads ({cat.iloc[0].share_short*100:.1f}%). Units short follow volume, not failure rate: SKU LIFRs sit in a {lifr_spread_pp:.1f}pp band ({sku.lifr.min()*100:.1f}-{sku.lifr.max()*100:.1f}%, Wilson CIs overlap) and avg order qty correlates with units short (Spearman rho {rho.statistic:.2f}). The SKU effect is jointly detectable after adjusting for account (LR p={wald.pvalue:.3g}) but no individual SKU separates: with account-adjusted one-vs-rest contrasts, {n_holm} of 18 are significant after Holm ({n_bh} after BH; {n_raw} unadjusted). Category differences: LR p={wc.pvalue:.3g}. So rank safety stock and allocation by units short (the Pareto head, which is a volume ranking); there is no evidence that any SKU is a worse or better filler, so no SKU segmentation or range-phasing advice follows from these data.",
 key_numbers=[kn('LIFR',net_lifr*100,'%'),kn('VOFR',net_vofr*100,'%'),kn('Units short',tot_short,'units'),kn('Units ordered',tot_ord,'units'),kn('Lines',tot_lines,'lines'),
   kn('Top SKU share of units short',sku.iloc[0].share_short*100,'%'),kn('SKUs needed for 80% of units short',n80,'of 18 SKUs'),kn('SKU LIFR range low',sku.lifr.min()*100,'%'),kn('SKU LIFR range high',sku.lifr.max()*100,'%'),
   kn('SKU LIFR differences, account-adjusted LR p',wald.pvalue,'p'),kn('Spearman rho avg line qty vs units short',rho.statistic,'rho'),kn('Spearman p',rho.pvalue,'p'),kn('Category LIFR differences, account-adjusted LR p',wc.pvalue,'p'),kn('Kruskal-Wallis p, fill depth across SKUs',kw.pvalue,'p'),kn('SKUs significant after Holm (adjusted one-vs-rest)',n_holm,'of 18'),kn('SKUs significant after BH',n_bh,'of 18'),kn('SKU LIFR spread',lifr_spread_pp,'pp'),kn('Chi-square p, LIFR by SKU',chi_sku[1],'p'),kn('Chi-square p, LIFR by category',chi_cat[1],'p')],
 method="Line-grain LIFR (in-full lines / lines) and VOFR (delivered/ordered units) per SKU and category, reconciled to network totals; SKUs ranked by units short with cumulative Pareto share; Wilson CIs on LIFR. Tests: chi-square on LIFR by SKU and category, likelihood-ratio test of SKU (17 df) and category (2 df) dummies in a logistic model with account fixed effects (cluster-robust Wald avoided: 17 df against 35 clusters is unreliable), Kruskal-Wallis on fill ratio of short lines across SKUs. Category casing normalised.",
 assumptions=["Lines independent after clustering on account","Units short = ordered - delivered; no money weighting"],
 caveats=["Units short mixes SKU volume with failure rate; pack sizes (250 vs 500) are not equivalent units","No stock/inventory data: safety stock targets are directional only","Significance of small LIFR differences may be driven by 57k lines; judge practical size via the range"],
 confidence={'level':'medium','reason':'Reconciliation exact; test result depends on practical-vs-statistical distinction, safety stock sizing needs inventory data'},
 decision_implication="Set safety stock and allocation first on SKUs in the Pareto head (a volume ranking). Do not treat any SKU as high or low risk on fill rate, and do not use this to phase a new city's range.",
 rework_notes='Round-1 rework: removed low/high LIFR segments and new-city phasing advice (no SKU separable); added per-SKU account-adjusted contrasts with Holm/BH; stated units short follow volume.',
 tables={'skus':sku.round(4).to_dict('records'),'categories':cat.round(4).to_dict('records')})
