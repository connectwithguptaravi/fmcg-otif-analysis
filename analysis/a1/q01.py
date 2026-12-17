import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, t, d = load()

# reconcile network figures: order grain vs line grain
net = {m: o[m].mean() for m in ['on_time', 'in_full', 'otif']}
lifr = l.in_full.mean(); vofr = l.delivered_qty.sum() / l.order_qty.sum()
recon = {
  'orders': len(o), 'lines': len(l),
  'otif_from_lines_min': l.groupby('order_id').otif.min().mean(),
  'ot_from_lines_min': l.groupby('order_id').on_time.min().mean(),
  'if_from_lines_min': l.groupby('order_id').in_full.min().mean(),
  'units_ordered_orders_vs_lines': (int(o.order_qty.sum()), int(l.order_qty.sum())),
  'units_delivered_orders_vs_lines': (int(o.delivered_qty.sum()), int(l.delivered_qty.sum())),
}
assert abs(recon['otif_from_lines_min'] - net['otif']) < 1e-12
assert recon['units_ordered_orders_vs_lines'][0] == recon['units_ordered_orders_vs_lines'][1]
nw_t = {m: o[m + '_target'].mean() if m != 'ot' else o['ot_target'].mean() for m in ['ot', 'if', 'otif']}

def agg(g):
    n = len(g)
    r = {'orders': n, 'units_ordered': g.order_qty.sum(), 'units_short': (g.order_qty - g.delivered_qty).sum(),
         'vofr': g.delivered_qty.sum() / g.order_qty.sum()}
    for m, tm in [('on_time', 'ot_target'), ('in_full', 'if_target'), ('otif', 'otif_target')]:
        k = g[m].sum(); lo, hi = wilson(k, n)
        r[m] = k / n; r[m + '_ci_lo'] = float(lo); r[m + '_ci_hi'] = float(hi)
        r[tm] = g[tm].mean()          # order-weighted target (identical within account)
        r[m + '_gap_pp'] = 100 * (k / n - g[tm].mean())
    r['otif_orders_gap'] = -(r['otif_gap_pp'] / 100) * n   # extra OTIF orders needed to hit target
    return pd.Series(r)

acc = o.groupby('customer_id').apply(agg)
lf = l.groupby('customer_id').agg(lines=('in_full', 'size'), lines_in_full=('in_full', 'sum'))
acc['lifr'] = lf.lines_in_full / lf.lines
acc = acc.join(c.set_index('customer_id'))
# RAG tiers on OTIF gap (pp): Green = meets/exceeds target; Amber = 0 to -15pp; Red = worse than -15pp
def rag(g): return 'Green' if g >= 0 else ('Amber' if g >= -15 else ('Red' if g >= -30 else 'Critical'))
acc['rag'] = acc.otif_gap_pp.map(rag)
acc = acc.sort_values('otif_gap_pp')
chain = o.groupby('chain').apply(agg)
chain['rag'] = chain.otif_gap_pp.map(rag)
chain['accounts'] = o.groupby('chain').customer_id.nunique()
chain = chain.sort_values('otif_gap_pp')
# order-weighted chain target check = mean of account targets weighted by orders
chk = (o.groupby('customer_id').apply(lambda g: g.otif_target.iloc[0] * len(g)).groupby(o.drop_duplicates('customer_id').set_index('customer_id').chain).sum()
       / o.groupby('chain').size())
assert np.allclose(chk.sort_index().values, chain.sort_index().otif_target.values)

net_row = agg(o)
print('Network', {k: round(float(v), 4) for k, v in net_row.items()}, 'LIFR', lifr)
print(acc[['chain', 'city', 'orders', 'otif', 'otif_target', 'otif_gap_pp', 'units_short', 'rag']].head(10))
print(acc.rag.value_counts().to_dict(), chain.rag.value_counts().to_dict())
print('accounts below own target: OT', (acc.on_time_gap_pp < 0).sum(), 'IF', (acc.in_full_gap_pp < 0).sum(), 'OTIF', (acc.otif_gap_pp < 0).sum())

cols = ['chain', 'city', 'orders', 'units_ordered', 'units_short', 'on_time', 'ot_target', 'on_time_gap_pp', 'in_full', 'if_target', 'in_full_gap_pp',
        'otif', 'otif_ci_lo', 'otif_ci_hi', 'otif_target', 'otif_gap_pp', 'vofr', 'lifr', 'rag']
tab_acc = acc.reset_index()[['customer_id'] + cols].round(4).to_dict('records')
tab_chain = chain.reset_index()[['chain', 'accounts', 'orders', 'units_short', 'on_time', 'ot_target', 'on_time_gap_pp', 'in_full', 'if_target', 'in_full_gap_pp',
        'otif', 'otif_ci_lo', 'otif_ci_hi', 'otif_target', 'otif_gap_pp', 'vofr', 'rag']].round(4).to_dict('records')
w = acc.iloc[0]; b = acc.iloc[-1]
save('q01', {
 'answer': f"Network OTIF is {pct(net['otif'])} against an order-weighted target of {pct(nw_t['otif'])} (gap {net_row.otif_gap_pp:.1f} pp); OT is {pct(net['on_time'])} vs {pct(nw_t['ot'])} and IF is {pct(net['in_full'])} vs {pct(nw_t['if'])}. "
           f"All {(acc.otif_gap_pp<0).sum()} of 35 accounts and all {(chain.otif_gap_pp<0).sum()} of 15 chains are below their own OTIF target; {(acc.rag=='Critical').sum()} are Critical (gap worse than -30 pp) and {(acc.rag=='Red').sum()} Red (-15 to -30 pp). "
           f"Worst account is {w.chain} {w.city} ({pct(w.otif)} vs {pct(w.otif_target)}, gap {w.otif_gap_pp:.1f} pp, {int(w.orders)} orders); the ranked table gives orders and units short behind every gap. "
           f"Churn cause cannot be proven from this data: no renewal field exists, so the gaps show service shortfall only.",
 'key_numbers': [kn('Network OTIF', net['otif'], 'fraction'), kn('Network OT', net['on_time'], 'fraction'), kn('Network IF', net['in_full'], 'fraction'),
   kn('Network LIFR', lifr, 'fraction'), kn('Network VOFR', vofr, 'fraction'),
   kn('Order-weighted OTIF target', nw_t['otif'], 'fraction'), kn('Order-weighted OT target', nw_t['ot'], 'fraction'), kn('Order-weighted IF target', nw_t['if'], 'fraction'),
   kn('Network OTIF gap', net_row.otif_gap_pp, 'pp'), kn('Network OTIF 95% CI low', net_row.otif_ci_lo, 'fraction'), kn('Network OTIF 95% CI high', net_row.otif_ci_hi, 'fraction'),
   kn('Orders', len(o), 'orders'), kn('Units short', net_row.units_short, 'units'),
   kn('Accounts below OTIF target', (acc.otif_gap_pp < 0).sum(), 'of 35'), kn('Accounts below OT target', (acc.on_time_gap_pp < 0).sum(), 'of 35'), kn('Accounts below IF target', (acc.in_full_gap_pp < 0).sum(), 'of 35'),
   kn('Critical accounts', (acc.rag == 'Critical').sum(), 'accounts'), kn('Red accounts', (acc.rag == 'Red').sum(), 'accounts'), kn('Amber accounts', (acc.rag == 'Amber').sum(), 'accounts'), kn('Green accounts', (acc.rag == 'Green').sum(), 'accounts')],
 'method': 'Metrics computed at order grain (OT/IF/OTIF = min of line flags, verified against lines) and line grain (LIFR, VOFR). Each account compared with its own target; gap in percentage points; Wilson 95% CI on rates. Chain targets/rates are order-weighted (pooled orders, target = order-weighted mean of account targets). RAG on OTIF gap: Green >= 0, Amber 0 to -15 pp, Red -15 to -30 pp, Critical worse than -30 pp (the -15 pp tier alone put all 35 accounts in one band, so a fourth tier was added to discriminate).',
 'assumptions': ['Period = orders placed 1 Mar - 30 Aug 2022; orders are treated as the unit', 'Targets are fixed per account over the period', 'Early deliveries count as on time (source definition)', 'RAG cut-offs (-15, -30 pp) are a judgement, not a contractual threshold'],
 'caveats': ['Churn/renewal cause cannot be proven: no renewal or contract data', 'No price data: impact in orders and units only', 'Small accounts have wide CIs (see Q02 for significance)', 'Reconciliation: ' + str(recon)],
 'confidence': {'level': 'high', 'reason': 'Direct descriptive computation on full population; network figures reconcile exactly between line and order grain.'},
 'decision_implication': 'Name recovery owners starting with the Critical accounts at the top of the ranked table (largest OTIF gap with volume); tell the Director that every account misses its own OTIF target and the network gap is structural, not account-specific; do not state service as proven cause of non-renewal.',
 'tables': {'accounts_ranked_by_otif_gap': tab_acc, 'chains_ranked_by_otif_gap': tab_chain, 'reconciliation': recon}})
# DAX: OTIF % = DIVIDE(SUM(fact_orders_aggregate[otif]), COUNTROWS(fact_orders_aggregate)); Gap = [OTIF %] - AVERAGEX(fact_orders_aggregate, fact_orders_aggregate[otif_target])
