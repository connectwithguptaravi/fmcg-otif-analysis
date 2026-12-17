import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, t, d = load()
N = len(o); L = len(l)
line = {'ot': l.on_time.mean(), 'if': l.in_full.mean(), 'otif': l.otif.mean()}
order = {'ot': o.on_time.mean(), 'if': o.in_full.mean(), 'otif': o.otif.mean()}
p = line['if']
n = o.n_lines.values
avg_lines = n.mean(); lines_per_order_line_weighted = (n**2).sum() / n.sum()
# Expected order IF under independence
e_pooled = np.mean(p ** n)
# order-weighted line rate (mean over orders of share of lines in full)
ow_line_rate = (o.lines_in_full / o.n_lines).mean()
# SKU-specific probability: product over order's lines
psku = l.groupby('product_id').in_full.mean(); l['p_sku'] = l.product_id.map(psku)
e_sku = l.groupby('order_id').p_sku.prod().mean()
# customer-specific line probability
pc = l.groupby('customer_id').in_full.mean(); l['p_cus'] = l.customer_id.map(pc)
e_cus = l.groupby('order_id').p_cus.prod().mean()
# single-line orders: observed vs line-level rate (should match if independent of order structure)
by_n = o.groupby(o.n_lines.clip(upper=6)).agg(orders=('in_full', 'size'), obs_if=('in_full', 'mean'), obs_otif=('otif', 'mean'), obs_ot=('on_time', 'mean')).reset_index()
by_n['exp_if_indep'] = by_n.n_lines.apply(lambda k: np.mean(p ** o.n_lines[o.n_lines.clip(upper=6) == k]))
by_n['ci_lo'] = wilson(by_n.obs_if * by_n.orders, by_n.orders)[0]; by_n['ci_hi'] = wilson(by_n.obs_if * by_n.orders, by_n.orders)[1]
p1 = o[o.n_lines == 1].in_full.mean()
# intra-order correlation of line failure: compare multi-line observed vs expected using single-line p
multi = o[o.n_lines > 1]; exp_multi = np.mean(p1 ** multi.n_lines); obs_multi = multi.in_full.mean()
# bootstrap CI of observed - expected (cluster by customer)
rng = np.random.default_rng(SEED)
cg = {k: (v.in_full.values, v.n_lines.values, v.lines_in_full.values) for k, v in o.groupby('customer_id')}; keys = list(cg); diffs = []
for _ in range(1000):
    ks = rng.choice(keys, len(keys)); y = np.concatenate([cg[k][0] for k in ks]); nn = np.concatenate([cg[k][1] for k in ks]); lf = np.concatenate([cg[k][2] for k in ks])
    pl = lf.sum() / nn.sum()   # line-level in-full (line-weighted)
    diffs.append(y.mean() - np.mean(pl ** nn))
dci = np.percentile(diffs, [2.5, 97.5])
# OTIF: expected under independence of OT (order-level) and IF
e_otif_indep = order['ot'] * e_pooled
# Decomposition of gap in IF (line -> order) pp
gap_if = 100 * (line['if'] - order['if']); gap_otif = 100 * (line['otif'] - order['otif'])
# multi-line effect explained: share of gap explained by independence expectation
expl = 100 * (line['if'] - e_pooled); resid = 100 * (e_pooled - order['if'])
# SKU sole-breaker analysis
ls = l.merge(o[['order_id', 'n_lines', 'on_time']].rename(columns={'on_time': 'order_ot'}), on='order_id')
bad = ls[ls.in_full == 0]
nfail = bad.groupby('order_id').size().rename('n_fail')
ls = ls.merge(nfail, left_on='order_id', right_index=True, how='left'); ls['n_fail'] = ls.n_fail.fillna(0)
sole = ls[(ls.in_full == 0) & (ls.n_fail == 1)]
sole_multi = sole[sole.n_lines > 1]
ob = o.copy(); ob['n_fail'] = ob.n_lines - ob.lines_in_full
exact1_multi = int(((ob.n_fail == 1) & (ob.n_lines > 1)).sum()); exact1_all = int((ob.n_fail == 1).sum())
assert len(sole_multi) == exact1_multi and len(sole) == exact1_all
assert exact1_all + int((ob.n_fail >= 2).sum()) == int((ob.in_full == 0).sum())
app_multi = ls[ls.n_lines > 1].groupby(['product_id', 'product_name', 'category']).size().rename('lines_in_multi_line_orders')
sk = sole_multi.groupby(['product_id', 'product_name', 'category']).size().rename('sole_breaker_orders').to_frame().join(app_multi).reset_index()
sk['sole_breaker_rate'] = sk.sole_breaker_orders / sk.lines_in_multi_line_orders
sk['share_of_sole_breaks'] = sk.sole_breaker_orders / sk.sole_breaker_orders.sum()
# sole breaker where order otherwise passes OTIF (on time)
sole_ot = sole_multi[sole_multi.order_ot == 1].groupby('product_id').size().rename('sole_breaker_and_on_time')
sk = sk.merge(sole_ot, left_on='product_id', right_index=True, how='left').sort_values('sole_breaker_orders', ascending=False).reset_index(drop=True)
sk['cum_share'] = sk.share_of_sole_breaks.cumsum()
lo, hi = wilson(sk.sole_breaker_orders, sk.lines_in_multi_line_orders); sk['rate_lo'] = lo; sk['rate_hi'] = hi
chi = stats.chi2_contingency(np.vstack([sk.sole_breaker_orders, sk.lines_in_multi_line_orders - sk.sole_breaker_orders]))
print(by_n.round(4)); print(sk.round(4).to_string())
print(dict(p=p, e_pooled=e_pooled, e_sku=e_sku, e_cus=e_cus, ow=ow_line_rate, obs=order['if'], p1=p1, obs_multi=obs_multi, exp_multi=exp_multi, dci=dci, chi=chi[1]))
share_single = float((o.n_lines == 1).mean())
top = sk.head(3)
save('q10', {
 'answer': f"Line-level LIFR is {pct(line['if'])} but order-level IF is {pct(order['if'])} ({gap_if:.1f} pp lower), and line OTIF {pct(line['otif'])} falls to {pct(order['otif'])} at order level, because an order passes only if every line does and {pct(1-share_single,0)} of orders carry 2+ lines (mean {avg_lines:.2f} lines/order). "
           f"If lines failed independently at the network rate, order IF would be {pct(e_pooled)} (SKU-specific rates {pct(e_sku)}, account-specific {pct(e_cus)}) versus {pct(order['if'])} observed: so independence reproduces the gap (observed minus expected {100*(order['if']-e_pooled):+.1f} pp, account-cluster bootstrap CI {100*dci[0]:+.1f} to {100*dci[1]:+.1f} pp, not distinguishable from zero): the gap is arithmetic of lines per order, not an extra order-level effect. "
           f"{len(sole_multi):,} multi-line orders fail IF only because of one short line; the top breakers are {', '.join(top.product_name)} ({pct(top.share_of_sole_breaks.sum(),0)} of such orders together), but sole-breaker rates per line are similar across SKUs (chi-square p={chi[1]:.2f}), so the SKU ranking is mostly noise and no SKU is a stand-out breaker. Caution: order OT rises with lines per order ({pct(by_n.obs_ot.iloc[0],0)} for 1-line orders vs {pct(by_n.obs_ot.iloc[-1],0)} for 6+), so splitting orders would help IF but not obviously OTIF.",
 'key_numbers': [kn('Line OT', line['ot'], 'fraction'), kn('Line IF (LIFR)', line['if'], 'fraction'), kn('Line OTIF', line['otif'], 'fraction'), kn('Order OT', order['ot'], 'fraction'), kn('Order IF', order['if'], 'fraction'), kn('Order OTIF', order['otif'], 'fraction'),
   kn('Gap line->order IF', gap_if, 'pp'), kn('Gap line->order OTIF', gap_otif, 'pp'), kn('Mean lines per order', avg_lines, 'lines'), kn('Share of orders with 2+ lines', 1 - share_single, 'fraction'),
   kn('Expected order IF under independence (pooled p)', e_pooled, 'fraction'), kn('Expected order IF (SKU-specific p)', e_sku, 'fraction'), kn('Expected order IF (account-specific p)', e_cus, 'fraction'),
   kn('Observed minus expected order IF', 100 * (order['if'] - e_pooled), 'pp'), kn('Observed-expected CI low', 100 * dci[0], 'pp'), kn('Observed-expected CI high', 100 * dci[1], 'pp'),
   kn('Single-line order IF', p1, 'fraction'), kn('Multi-line orders observed IF', obs_multi, 'fraction'), kn('Multi-line expected IF (indep., single-line p)', exp_multi, 'fraction'),
   kn('Multi-line orders failing IF via exactly one short line', len(sole_multi), 'orders'), kn('Orders failing IF via exactly one short line (all)', exact1_all, 'orders'), kn('Failed IF orders', int((o.in_full == 0).sum()), 'orders'),
   kn('Top sole-breaker SKU orders', sk.sole_breaker_orders.iloc[0], 'orders'), kn('Top-3 SKUs share of sole-breaker orders', top.share_of_sole_breaks.sum(), 'fraction'), kn('Chi-square p, sole-breaker rate across SKUs', chi[1], 'p-value'), kn('Orders', N, 'orders'), kn('Lines', L, 'lines')],
 'method': 'Line vs order rates from the line and order tables (reconciled; timeliness is identical for all lines of an order, so OT is order-level by construction). Expected order IF under independence = mean over orders of p^n_lines with p = LIFR; variants with SKU-specific and account-specific p. Single-line order IF checks the base rate; multi-line observed vs expected checks within-order clustering. Observed-expected CI by account-cluster bootstrap (1,000). SKU ranking: multi-line orders where exactly one line is short and that SKU is the short line; rate per SKU line in multi-line orders with Wilson CI; chi-square across SKUs; reconciled to total failed orders.',
 'assumptions': ['Line failures treated as Bernoulli with probability p for the independence benchmark', 'Sole breaker = only short line in an order with 2+ lines'],
 'caveats': ['Independence benchmark ignores line-level heterogeneity beyond SKU/account (variants shown)', f"Using the single-line order IF ({pct(p1)}) as the per-line rate, multi-line orders show observed IF {pct(obs_multi)} vs {pct(exp_multi)} expected, so a single independence parameter is only approximate; the pooled-rate benchmark is the headline", 'No stock data: cannot say whether sole breakers are stock-outs or allocation choices', 'Associations only'],
 'confidence': {'level': 'high', 'reason': 'Large samples; the arithmetic of lines per order explains most of the gap and the reconciliation is exact.'},
 'decision_implication': 'Do not read the 66% line rate as service quality: the customer experiences order-level 53% IF because of multi-line orders. Fixing IF means fixing shortages at line level across all SKUs, not a few villains: sole-breaker rates are similar across SKUs. Trial splitting of large multi-line orders (4+ lines, observed IF 25% or lower) with a few accounts and measure OTIF, not just IF, because single-line orders are the least on time; protect the top sole-breaker SKUs in the table as a low-cost first step.',
 'tables': {'by_lines_per_order': by_n.round(5).to_dict('records'), 'sku_sole_breaker_ranking': sk.round(5).to_dict('records'), 'reconciliation': {'failed_if_orders': int((o.in_full == 0).sum()), 'exactly_one_short_line': exact1_all, 'two_or_more_short_lines': int((ob.n_fail >= 2).sum()), 'sole_multi_line': len(sole_multi), 'sole_single_line_orders': exact1_all - len(sole_multi)}}})
# DAX: Order IF = DIVIDE(SUM(fact_orders_aggregate[in_full]), COUNTROWS(fact_orders_aggregate)); Expected IF = AVERAGEX(fact_orders_aggregate, POWER([LIFR], fact_orders_aggregate[n_lines]))
