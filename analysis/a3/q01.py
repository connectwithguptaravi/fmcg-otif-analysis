import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.cluster import KMeans
o, l, c, p, t, d = load()
# reconciliation
net = dict(OT=o.on_time.mean(), IF=o.in_full.mean(), OTIF=o.otif.mean(), LIFR=l.in_full.mean(), VOFR=l.delivered_qty.sum()/l.order_qty.sum())
assert (o.groupby('order_id').otif.first().sum() == l.groupby('order_id').otif.min().sum())
units = l.groupby('customer_id').agg(units_ordered=('order_qty','sum'), units_short=('units_short','sum'))
a = o.groupby('customer_id').agg(chain=('chain','first'), city=('city','first'), orders=('order_id','count'), ot=('on_time','mean'), if_=('in_full','mean'), otif=('otif','mean'),
        ot_t=('ot_target','first'), if_t=('if_target','first'), otif_t=('otif_target','first')).join(units)
a['k_otif'] = o.groupby('customer_id').otif.sum()
a['otif_lo'], a['otif_hi'] = wilson(a.k_otif, a.orders)
for m in ['ot','if','otif']:
    a[f'{m}_gap'] = (a[m if m!='if' else 'if_'] - a[f'{m}_t'] if m!='if' else a['if_'] - a['if_t'])
a['otif_gap_pp'] = a.otif_gap*100
# RAG tiers on OTIF gap (pp): Red <= -40, Amber -40..-30, Yellow -30..-2 (still below target), Green >= -2
a['rag'] = pd.cut(a.otif_gap_pp, [-1e9,-40,-30,-2,1e9], labels=['Red','Amber','Yellow','Green'])
a = a.sort_values('otif_gap').reset_index()
a['units_short_share'] = a.units_short / a.units_short.sum()
# chain rollups (order-weighted)
o['tgt_otif_w'] = o.otif_target
ch = o.groupby('chain').agg(orders=('order_id','count'), ot=('on_time','mean'), if_=('in_full','mean'), otif=('otif','mean'), ot_t=('ot_target','mean'), if_t=('if_target','mean'), otif_t=('otif_target','mean'))
ch['otif_gap_pp'] = (ch.otif-ch.otif_t)*100; ch['ot_gap_pp']=(ch.ot-ch.ot_t)*100; ch['if_gap_pp']=(ch['if_']-ch.if_t)*100
ch = ch.join(l.groupby('chain').units_short.sum()).sort_values('otif_gap_pp')
ch['rag'] = pd.cut(ch.otif_gap_pp, [-1e9,-40,-30,-2,1e9], labels=['Red','Amber','Yellow','Green'])
net_tgt = dict(OT=o.ot_target.mean(), IF=o.if_target.mean(), OTIF=o.otif_target.mean())
# lens: segment accounts by gap profile (kmeans on OT gap, IF gap) k=3 - which lever dominates
X = a[['ot_gap','if_gap']].values*100
km = KMeans(3, n_init=10, random_state=42).fit(X)
a['cluster'] = km.labels_
cl = a.groupby('cluster').agg(n=('customer_id','count'), ot_gap_pp=('ot_gap', lambda s: s.mean()*100), if_gap_pp=('if_gap', lambda s: s.mean()*100), otif_gap_pp=('otif_gap_pp','mean'), orders=('orders','sum')).reset_index()
print(a[['customer_id','chain','city','orders','otif','otif_t','otif_gap_pp','rag','units_short']].to_string())
print(ch.to_string()); print(cl)
n_rag = a.rag.value_counts().to_dict(); ncr = ch.rag.value_counts().to_dict()
below = int((a.otif_gap<0).sum())
write('q01',
 answer=f"Network OTIF is {net['OTIF']*100:.1f}% against an order-weighted target of {net_tgt['OTIF']*100:.1f}% (gap {(net['OTIF']-net_tgt['OTIF'])*100:.1f}pp); OT is {net['OT']*100:.1f}% vs {net_tgt['OT']*100:.1f}% and IF {net['IF']*100:.1f}% vs {net_tgt['IF']*100:.1f}%. {below} of 35 accounts are below their own OTIF target and {n_rag.get('Red',0)} are Red (40pp or more short); the worst account is {a.iloc[0].chain} {a.iloc[0].city} ({a.iloc[0].otif_gap_pp:.1f}pp, {int(a.iloc[0].orders)} orders). Start named recovery owners with the Red accounts and chains ranked in the table; service-vs-target gaps cannot prove why any customer churned.",
 key_numbers=[kn('Network OTIF',net['OTIF']*100,'%'),kn('Network OT',net['OT']*100,'%'),kn('Network IF',net['IF']*100,'%'),kn('LIFR',net['LIFR']*100,'%'),kn('VOFR',net['VOFR']*100,'%'),
   kn('Network OTIF target (order-weighted)',net_tgt['OTIF']*100,'%'),kn('Network OTIF gap',(net['OTIF']-net_tgt['OTIF'])*100,'pp'),
   kn('Accounts below own OTIF target',below,'of 35 accounts'),kn('Red accounts',n_rag.get('Red',0),'accounts'),kn('Amber accounts',n_rag.get('Amber',0),'accounts'),kn('Yellow accounts',n_rag.get('Yellow',0),'accounts'),kn('Red chains',ncr.get('Red',0),'of 15 chains'),kn('Orders',len(o),'orders'),kn('Units short',l.units_short.sum(),'units')],
 method="Order-grain OT/IF/OTIF (min of line flags, reconciled to lines) and line-grain LIFR/VOFR. Each account compared with its own target; Wilson 95% CI on account OTIF; chain figures pooled over orders (order-weighted), chain target = order-weighted mean of account targets. RAG on OTIF gap. K-means (k=3, seed 42) on the OT-gap/IF-gap pair as a segmentation lens.",
 assumptions=["RAG on OTIF gap: Red <= -40pp, Amber -40 to -30pp, Yellow -30 to -2pp (below target but nearer), Green >= -2pp (judgement thresholds, adjustable); no account or chain is Green","Network target = order-weighted mean of account targets","Early deliveries count as on time (source flag)"],
 caveats=["Gap is not statistically tested here (see Q02)","No churn/renewal field: cannot show service caused non-renewal","Units only; no money"],
 confidence={'level':'high','reason':'Complete data, figures reconcile exactly; thresholds are a convention'},
 decision_implication="Assign recovery owners to Red accounts in order of OTIF gap and volume; tell the Director network OTIF is far below target while avoiding any churn-cause claim.",
 tables={'accounts':a[['customer_id','chain','city','orders','units_short','ot','if_','otif','otif_lo','otif_hi','ot_t','if_t','otif_t','ot_gap','if_gap','otif_gap_pp','rag','cluster']].round(4).astype(object).to_dict('records'),
         'chains':ch.reset_index().round(4).astype(object).to_dict('records'),'gap_clusters':cl.round(3).to_dict('records')})
