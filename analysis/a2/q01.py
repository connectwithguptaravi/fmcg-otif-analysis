import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, p, t, d = load()
M = ['on_time','in_full','otif']
# reconcile orders from lines
chk = l.groupby('order_id')[M].min().reindex(o.order_id)
recon = bool((chk.values == o[M].values).all())
net = {m: o[m].mean() for m in M}
net['LIFR'] = l.in_full.mean(); net['VOFR'] = l.delivered_qty.sum()/l.order_qty.sum()
net_tgt = {m: o[m.replace('on_time','ot').replace('in_full','if')+'_target'].mean() if False else None for m in M}
tg = {'on_time':'ot_target','in_full':'if_target','otif':'otif_target'}
net_tgt = {m: o[tg[m]].mean() for m in M}   # order-weighted average of own targets
# account table
un = l.groupby('customer_id').agg(units_ordered=('order_qty','sum'), units_short=('units_short','sum'), lines=('in_full','size'), lines_in_full=('in_full','sum'))
a = o.groupby(['customer_id','chain','city']).agg(orders=('otif','size'), **{m:(m,'mean') for m in M}, ot_target=('ot_target','first'), if_target=('if_target','first'), otif_target=('otif_target','first'), otif_orders=('otif','sum')).reset_index().set_index('customer_id').join(un)
for m in M:
    a[m+'_gap_pp'] = (a[m]-a[tg[m]])*100
a['LIFR'] = a.lines_in_full/a.lines; a['VOFR'] = 1-a.units_short/a.units_ordered
a['otif_orders_shortfall'] = (a.otif_target-a.otif)*a.orders   # extra passing orders needed to hit own target
a['units_short_share'] = a.units_short/a.units_short.sum()
# RAG on OTIF gap (pp): Green >= -2 (within noise of target), Amber -2 to -10, Red < -10
def rag(g): return 'Green' if g >= 0 else ('Yellow' if g >= -30 else ('Amber' if g >= -40 else 'Red'))
a['rag'] = a.otif_gap_pp.map(rag)
a = a.sort_values('otif_gap_pp')
# chains: order-weighted
a['w_otif_t'] = a.otif_target*a.orders
def chain_roll(g):
    n = g.orders.sum()
    r = {'accounts': len(g), 'orders': n, 'units_short': g.units_short.sum()}
    for m in M:
        r[m] = (g[m]*g.orders).sum()/n; r[m+'_target'] = (g[tg[m]]*g.orders).sum()/n; r[m+'_gap_pp'] = (r[m]-r[m+'_target'])*100
    r['otif_orders_shortfall'] = (r['otif_target']-r['otif'])*n
    r['rag'] = rag(r['otif_gap_pp'])
    return pd.Series(r)
ch = a.groupby('chain').apply(chain_roll).sort_values('otif_gap_pp')
print(a[['chain','city','orders','otif','otif_target','otif_gap_pp','units_short','rag']].to_string())
print(ch[['accounts','orders','otif','otif_target','otif_gap_pp','units_short','rag']].to_string())
n_below = {m: int((a[m+'_gap_pp'] < 0).sum()) for m in M}
n_red = int((a.rag=='Red').sum()); n_amber=int((a.rag=='Amber').sum()); n_green=int((a.rag=='Green').sum()); n_yellow=int((a.rag=='Yellow').sum())
top5 = a.head(5)
top5_share_units = top5.units_short.sum()/a.units_short.sum()
tot_short = a.otif_orders_shortfall.clip(lower=0).sum()
save('q01',
 answer=(f"Network OTIF is {net['otif']*100:.1f}% against an order-weighted own-target of {net_tgt['otif']*100:.1f}% (gap {(net['otif']-net_tgt['otif'])*100:.1f}pp); OT {net['on_time']*100:.1f}% vs {net_tgt['on_time']*100:.1f}%, IF {net['in_full']*100:.1f}% vs {net_tgt['in_full']*100:.1f}%. "
         f"{n_below['otif']} of 35 accounts are below their own OTIF target, {n_red} Red (gap worse than -40pp), {n_amber} Amber (-30 to -40pp), {n_yellow} Yellow (0 to -30pp), {n_green} Green (at/above target); the 5 worst accounts hold {top5_share_units*100:.0f}% of units short. "
         f"Start recovery owners with the Red list ranked in the table (worst: {a.index[0]} {a.chain.iloc[0]} {a.city.iloc[0]}, {a.otif_gap_pp.iloc[0]:.1f}pp). Service gaps are measured; that they caused non-renewal cannot be proven from this data."),
 key_numbers=[kn('Network OTIF',net['otif'],'fraction'),kn('Network OT',net['on_time'],'fraction'),kn('Network IF',net['in_full'],'fraction'),kn('Network LIFR',net['LIFR'],'fraction'),kn('Network VOFR',net['VOFR'],'fraction'),
   kn('Network OTIF target (order-weighted)',net_tgt['otif'],'fraction'),kn('Accounts below OTIF target',n_below['otif'],'of 35'),kn('Accounts Red/Amber/Yellow/Green',[n_red,n_amber,n_yellow,n_green],'accounts'),
   kn('Orders (n)',len(o),'orders'),kn('Units short total',int(l.units_short.sum()),'units'),kn('Extra OTIF orders needed to hit all own targets (sum of shortfalls)',tot_short,'orders')],
 method="Order-level flags (min of line flags, reconciled to lines) averaged per account and compared with the account's own target (percentage-point gap); chains rolled up as order-weighted sums; LIFR = lines in full/lines; VOFR = units delivered/ordered. Volume behind the gap = orders, units short and OTIF orders needed to reach target.",
 assumptions=["RAG on OTIF gap: Green >= 0; Yellow 0 to -30pp; Amber -30 to -40pp; Red worse than -40pp. Thresholds are a judgement chosen to separate the observed distribution, not statistical (see Q02 for significance)","Network target = order-weighted mean of account targets"],
 caveats=["Churn cause cannot be proven: no renewal/churn field","Units only, no money","Account n ~ 800-1,200 orders so +-3pp noise on OTIF per account"],
 confidence={'level':'high','reason':f"Reconciles exactly to data (order flags = min of lines: {recon}); descriptive, full population."},
 decision_implication="Name recovery owners for Red accounts/chains first (ordered by OTIF gap, then by orders/units short); tell the Director the network is below target on all three metrics, without asserting service caused churn.",
 tables={'accounts_ranked_by_otif_gap':a.reset_index()[['customer_id','chain','city','orders','on_time','if_target' if False else 'in_full','otif','ot_target','if_target','otif_target','on_time_gap_pp','in_full_gap_pp','otif_gap_pp','units_ordered','units_short','LIFR','VOFR','otif_orders_shortfall','rag']].to_dict('records'),
   'chains_order_weighted':ch.reset_index().to_dict('records'),'reconciles_to_lines':recon})
