import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from common import _c
import statsmodels.formula.api as smf
o, l, c, p, t, d = load()
l['category'] = l.category.str.title()
# line vs order rates
rates = dict(LIFR=l.in_full.mean(), order_IF=o.in_full.mean(), line_OT=l.on_time.mean(), order_OT=o.on_time.mean(), line_OTIF=l.otif.mean(), order_OTIF=o.otif.mean())
assert abs(l.groupby('order_id').in_full.min().mean()-rates['order_IF'])<1e-12
# by lines per order: observed vs expected under independence (p^n using network LIFR and account-level LIFR)
acc_lifr = l.groupby('customer_id').in_full.mean(); o['p_acc'] = o.customer_id.map(acc_lifr)
o['exp_net'] = rates['LIFR']**o.n_lines; o['exp_acc'] = o.p_acc**o.n_lines
byn = o.groupby('n_lines').agg(orders=('in_full','size'), observed_IF=('in_full','mean'), expected_indep_network=('exp_net','mean'), expected_indep_account=('exp_acc','mean'))
byn['obs_minus_exp_pp'] = (byn.observed_IF-byn.expected_indep_network)*100
exp_total_net = o.exp_net.mean(); exp_total_acc = o.exp_acc.mean()
# independence test: within orders with >=2 lines, count of failing lines vs binomial; also pairwise correlation of line failures within order
m = o[o.n_lines>=2]
# observed IF vs expected -> z via sum of Bernoulli variance
var = (o.exp_acc*(1-o.exp_acc)).sum(); z = (o.in_full.sum()-o.exp_acc.sum())/np.sqrt(var)
# mean line-fail correlation within multi-line orders: ICC via logit mixed? simple: P(line2 fail | line1 fail) 
l = l.merge(o[['order_id','n_lines']], on='order_id')
l['fail'] = 1-l.in_full
mm = l[l.n_lines>=2].copy(); mm['k_fail_others'] = mm.groupby('order_id').fail.transform('sum')-mm.fail; mm['n_others'] = mm.n_lines-1
p_fail_given_other = mm[mm.k_fail_others>0].fail.mean()
p_fail_given_none = mm[mm.k_fail_others==0].fail.mean()
# decomposition: share of line->order gap explained by lines per order (the independence benchmark)
gap = rates['LIFR']-rates['order_IF']; explained = rates['LIFR']-exp_total_acc
# SKU breakers: orders (>=2 lines) where exactly one line fails IF and it is this SKU
cnt = l.groupby('order_id').fail.transform('sum')
brk = l[(l.n_lines>=2)&(cnt==1)&(l.fail==1)].groupby(['product_name','category']).size().rename('sole_failing_orders')
# also OTIF breakers: lines failing OTIF where all other lines pass otif
l['ofail'] = 1-l.otif; ocnt = l.groupby('order_id').ofail.transform('sum')
obrk = l[(l.n_lines>=2)&(ocnt==1)&(l.ofail==1)].groupby('product_name').size().rename('sole_otif_failing_orders')
expo = l[l.n_lines>=2].groupby('product_name').size().rename('lines_in_multiline_orders')
sk = pd.concat([brk.reset_index().set_index('product_name'), obrk, expo], axis=1).reset_index()
sk['sole_fail_rate_per_100_lines'] = sk.sole_failing_orders/sk.lines_in_multiline_orders*100
sk = sk.sort_values('sole_failing_orders', ascending=False); sk['share'] = sk.sole_failing_orders/sk.sole_failing_orders.sum(); sk['cum_share'] = sk.share.cumsum()
tot_sole = int(sk.sole_failing_orders.sum())
# orders failing IF because of exactly one line (multi-line) and share of all IF failures
if_fail = int((o.in_full==0).sum()); multi_if_fail = int(((o.in_full==0)&(o.n_lines>=2)).sum())
# test whether SKUs differ in sole-fail propensity (chi-square on sole-fail vs not among multi-line lines)
mm2 = l[l.n_lines>=2].copy(); mm2['sole'] = ((cnt[mm2.index]==1)&(mm2.fail==1)).astype(int)
chi = stats.chi2_contingency(pd.crosstab(mm2.product_name, mm2.sole))
# sensitivity to order size: sole-fail rate relative to order qty? skip. Simulation: if every SKU had equal LIFR, how much OTIF/IF would a given SKU fix? Fix top-3 SKUs
top3 = sk.product_name.head(3).tolist()
l2 = l.copy(); l2.loc[l2.product_name.isin(top3),'fail'] = 0
if_after = float((1-l2.groupby('order_id').fail.max()).mean())
o['lines_c'] = np.where(o.n_lines>=4,'4+',o.n_lines.astype(str))
bl = o.groupby('lines_c').agg(orders=('otif','size'), OTIF=('otif','mean'), OT=('on_time','mean'), IF=('in_full','mean')).reset_index()
bl['OTIF_lo'], bl['OTIF_hi'] = wilson(o.groupby('lines_c').otif.sum().values, bl.orders.values)
B = bl.set_index('lines_c')
top3_share = float(sk.share.head(3).sum()); chance3 = 3/len(sk)
single_if_fail = int(((o.in_full==0)&(o.n_lines==1)).sum())
print(bl); print(top3_share, chance3, if_after)
print(rates); print(byn.round(4)); print(exp_total_net, exp_total_acc, z, p_fail_given_other, p_fail_given_none, chi[1]); print(sk.round(3).to_string()); print(if_after)
write('q10',
 answer=f"Line-level in-full (LIFR) is {rates['LIFR']*100:.1f}% but order-level IF is {rates['order_IF']*100:.1f}% and OTIF {rates['order_OTIF']*100:.1f}% (line OTIF {rates['line_OTIF']*100:.1f}%), because an order passes only if every one of its lines does: with the observed lines per order (mean {o.n_lines.mean():.2f}), independent line failures would give order IF of {exp_total_acc*100:.1f}% (account-level LIFR) vs {rates['order_IF']*100:.1f}% observed, so lines per order explains {explained/gap*100:.0f}% of the {gap*100:.1f}pp line-to-order gap. Within multi-line orders a line is more likely to fail when another line did (P={p_fail_given_other*100:.1f}% vs {p_fail_given_none*100:.1f}%), a gap that mostly reflects account-to-account differences, since observed order IF matches the account-level independence benchmark (z={z:.2f}). {tot_sole:,} multi-line orders failed IF through exactly one line; {sk.iloc[0].product_name}, {sk.iloc[1].product_name} and {sk.iloc[2].product_name} lead, but SKU counts are close to each other (chi-square p={chi[1]:.2f}), so there is no small set of SKUs to protect (the top 3 hold {top3_share*100:.0f}% of these orders; equal shares would give {chance3*100:.0f}%). Splitting orders is not a free win: order OTIF is {B.loc['1','OTIF']*100:.0f}% at 1 line, {B.loc['2','OTIF']*100:.0f}% at 2, {B.loc['3','OTIF']*100:.0f}% at 3 and {B.loc['4+','OTIF']*100:.0f}% at 4+, because order IF falls with lines ({B.loc['1','IF']*100:.0f}% to {B.loc['4+','IF']*100:.0f}%) while on-time rises ({B.loc['1','OT']*100:.0f}% to {B.loc['4+','OT']*100:.0f}%) and 1-line orders are the least on-time. The order type to nudge is 4+ lines (toward 2-3 lines); splitting further to single lines would put orders in the least on-time group. This is an association by order size; treatment at account level is the other lever.",
 key_numbers=[kn('LIFR (line in full)',rates['LIFR']*100,'%'),kn('Order IF',rates['order_IF']*100,'%'),kn('Gap LIFR - order IF',gap*100,'pp'),kn('Line OTIF',rates['line_OTIF']*100,'%'),kn('Order OTIF',rates['order_OTIF']*100,'%'),
   kn('Mean lines per order',o.n_lines.mean(),'lines'),kn('Expected order IF under independence (network LIFR^n)',exp_total_net*100,'%'),kn('Expected order IF under independence (account LIFR^n)',exp_total_acc*100,'%'),kn('Share of line-to-order gap explained by lines per order',explained/gap*100,'%'),
   kn('Z of observed vs expected IF (account level)',z,'z'),kn('P(line fails | another line in order failed)',p_fail_given_other*100,'%'),kn('P(line fails | no other failure)',p_fail_given_none*100,'%'),
   kn('Multi-line orders failing IF via exactly one line',tot_sole,'orders'),kn('Orders failing IF (all)',if_fail,'orders'),kn('Single-line share of orders',(o.n_lines==1).mean()*100,'%'),kn('Top SKU sole-failing orders',sk.iloc[0].sole_failing_orders,'orders'),kn('Chi-square p, sole-fail propensity across SKUs',chi[1],'p'),kn('Order IF if top-3 SKUs never failed in any order, incl. single-line (arithmetic upper bound)',if_after*100,'%'),kn('Top-3 SKUs share of sole-failing multi-line orders',top3_share*100,'%'),kn('Share expected by chance for 3 of 18 SKUs',chance3*100,'%'),kn('Order OTIF, 1 line',B.loc['1','OTIF']*100,'%'),kn('Order OTIF, 2 lines',B.loc['2','OTIF']*100,'%'),kn('Order OTIF, 3 lines',B.loc['3','OTIF']*100,'%'),kn('Order OTIF, 4+ lines',B.loc['4+','OTIF']*100,'%'),kn('Order OT, 1 line',B.loc['1','OT']*100,'%'),kn('Order OT, 4+ lines',B.loc['4+','OT']*100,'%'),kn('Order IF, 1 line',B.loc['1','IF']*100,'%'),kn('Order IF, 4+ lines',B.loc['4+','IF']*100,'%')],
 method="Line and order rates reconciled to source flags. Expected order IF under independence = mean over orders of p^n_lines, with p the network LIFR and (more accurately) the account's own LIFR; compared by lines per order and in total (z-test using Bernoulli variance). Dependence among lines checked by P(fail | another line failed). SKUs ranked by number of multi-line orders where that SKU's line was the only line not in full (and the same for OTIF); exposure-normalised rates and a chi-square across SKUs. Counterfactual (arithmetic, all orders including single-line): set top-3 SKUs to never fail IF. OTIF by lines per order (1, 2, 3, 4+) with Wilson CI added.",
 assumptions=["Independence benchmark uses account-level line failure probability, ignoring SKU and order-size differences","'Only failing line' defined on in-full, among orders with 2 or more lines"],
 caveats=[f"Single-line orders ({(o.n_lines==1).mean()*100:.0f}% of orders) cannot have an 'otherwise good' order and are excluded from the SKU ranking","Counterfactual of SKU fixes is arithmetic, not a forecast, and the top-3 figure also removes single-line failures, which the SKU ranking excludes; top 3 of 18 SKUs would hold about 17% of sole-failing orders by chance alone","No stock data to say why a SKU short-ships"],
 confidence={'level':'high','reason':'Gap reconciles to the data and the independence benchmark; SKU ranking differences are small relative to noise (see chi-square)'},
 decision_implication="Nudge customers placing 4+ line orders (OTIF 22%) toward 2-3 line orders (32-33%); do not nudge toward 1-line orders (28%, least on-time). Do not expect a short SKU list to fix order IF; top-ranked SKUs are only a starting point for allocation.",
 rework_notes='Round-1 rework: added OTIF/OT/IF by lines (1,2,3,4+); nudge now targets 4+ line orders only, not single-line; top-3 never-fail figure labelled as including single-line failures, with chance share (3/18) given.',
 tables={'otif_by_lines':bl.round(4).to_dict('records'),'by_lines_per_order':byn.reset_index().round(4).to_dict('records'),'sku_breakers':sk.round(4).to_dict('records')})
