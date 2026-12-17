import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from common import _c
from sklearn.cluster import KMeans
o, l, c, p, t, d = load()
W = dict(gap=0.40, signif=0.15, trend=0.20, volume=0.25)
o['late'] = (o.order_placement_date>='2022-07-01').astype(int)
def build(df):
    g = df.groupby('chain'); r = pd.DataFrame({'orders':g.size(), 'otif':g.otif.mean(), 'target':g.otif_target.mean()})
    r['gap_pp'] = (r.otif-r.target)*100
    r['se'] = np.sqrt(r.otif*(1-r.otif)/r.orders)
    # significance: z of shortfall against the order-weighted chain target (binomial SE under the target)
    r['z'] = (r.otif-r.target)/np.sqrt(r.target*(1-r.target)/r.orders)
    a = df[df.late==0].groupby('chain').otif.agg(['mean','size']); b = df[df.late==1].groupby('chain').otif.agg(['mean','size'])
    r['otif_mar_jun'] = a['mean']; r['otif_jul_aug'] = b['mean']; r['trend_pp'] = (b['mean']-a['mean'])*100
    r['trend_se_pp'] = np.sqrt(a['mean']*(1-a['mean'])/a['size']+b['mean']*(1-b['mean'])/b['size'])*100
    r['volume_share'] = r.orders/len(df)
    return r
def score(r, w=W):
    s = pd.DataFrame(index=r.index)
    mm = lambda x: (x-x.min())/(x.max()-x.min())*100 if x.max()>x.min() else x*0
    s['gap'] = mm(-r.gap_pp); s['signif'] = mm(-r.z); s['trend'] = mm(-r.trend_pp); s['volume'] = mm(r.volume_share)
    return sum(w[k]*s[k] for k in w), s
r = build(o); r['score'], comp = score(r)
r = r.join(comp.add_prefix('s_')); r['rank'] = r.score.rank(ascending=False, method='min').astype(int)
# Holm-adjusted p for shortfall (one-sided binomial normal approx -> exact)
pv = []
for ch_, row in r.iterrows():
    k = int(o[o.chain==ch_].otif.sum()); pv.append(stats.binomtest(k, int(row.orders), float(row.target), alternative='less').pvalue)
r['p_holm'] = holm(pv)
# trend significance (two-proportion z, Holm over 15)
r['trend_p'] = 2*stats.norm.sf(np.abs(r.trend_pp/r.trend_se_pp)); r['trend_p_holm'] = holm(r.trend_p.values)
# robustness: (1) Dirichlet weight perturbation, (2) order bootstrap of ranks
rng = np.random.default_rng(42); ranks = []
for _ in range(2000):
    w = rng.dirichlet(np.array(list(W.values()))*20); wd = dict(zip(W.keys(), w))
    sc, _ = score(r, wd); ranks.append(sc.rank(ascending=False).values)
ranks = np.array(ranks); r['rank_p5_weights'] = np.percentile(ranks,5,axis=0); r['rank_p95_weights'] = np.percentile(ranks,95,axis=0)
bk = []
idx = np.arange(len(o))
for _ in range(300):
    bs = o.iloc[rng.integers(0, len(o), len(o))]; rb = build(bs); sc,_ = score(rb); bk.append(sc.reindex(r.index).rank(ascending=False).values)
bk = np.array(bk); r['rank_p5_boot'] = np.percentile(bk,5,axis=0); r['rank_p95_boot'] = np.percentile(bk,95,axis=0)
r['top5_prob_boot'] = (bk<=5).mean(axis=0)
# lens: segmentation of chains (k-means on standardised gap, trend, volume)
Z = (r[['gap_pp','trend_pp','volume_share']]-r[['gap_pp','trend_pp','volume_share']].mean())/r[['gap_pp','trend_pp','volume_share']].std()
r['segment'] = KMeans(3, n_init=10, random_state=42).fit_predict(Z)
r = r.sort_values('score', ascending=False)
r['tier'] = pd.cut(r.score, [-1,33,55,101], labels=['Monitor','Elevated','Priority'])
def reason(row):
    out = [f"OTIF {row.otif*100:.1f}% vs target {row.target*100:.1f}% ({row.gap_pp:+.1f}pp, p_holm<0.001)" if row.p_holm<0.001 else f"OTIF gap {row.gap_pp:+.1f}pp (p_holm={row.p_holm:.3f})"]
    out.append(f"Jul-Aug vs Mar-Jun {row.trend_pp:+.1f}pp" + ("" if row.trend_p_holm<0.05 else " (not significant)"))
    out.append(f"{row.volume_share*100:.1f}% of orders"); return '; '.join(out)
r['reason'] = r.apply(reason, axis=1)
print(r[['orders','otif','target','gap_pp','trend_pp','trend_p_holm','volume_share','score','rank','rank_p5_weights','rank_p95_weights','rank_p5_boot','rank_p95_boot','tier']].round(3).to_string())
print(r.reason.head(5).to_string())
top5 = r.head(5)
tr_sig = int((r.trend_p_holm<0.05).sum())
write('q11',
 answer=f"All 15 chains are far below target (every Holm-adjusted p < 0.05), so the ranking is driven by size of gap, volume and trend: the priority watchlist is {', '.join(top5.index[:5])} (scores {top5.score.min():.0f}-{top5.score.max():.0f} of 100). {top5.index[0]} ranks first with OTIF {top5.iloc[0].otif*100:.1f}% against {top5.iloc[0].target*100:.1f}% and {top5.iloc[0].volume_share*100:.1f}% of orders. Recent trend barely separates chains ({tr_sig} of 15 chains show a significant Jul-Aug vs Mar-Jun change after Holm), so the order of calls rests on gap and volume. This is a service-risk proxy, not evidence of churn or non-renewal intent.",
 key_numbers=[kn('Chains scored',len(r),'chains')]+[kn(f'Rank {int(row["rank"])}: {ch_}',row.score,'score (0-100)') for ch_,row in r.head(8).iterrows()]+
  [kn('Chains with significant shortfall (Holm)',int((r.p_holm<0.05).sum()),'of 15'),kn('Chains with significant trend change (Holm)',tr_sig,'of 15'),kn('Top-1 chain OTIF gap',r.iloc[0].gap_pp,'pp'),kn('Largest chain volume share',r.volume_share.max()*100,'%'),kn('Top-5 membership probability, top-ranked chain (bootstrap)',r.iloc[0].top5_prob_boot*100,'%'),kn('Median rank-range width under weight perturbation',(r.rank_p95_weights-r.rank_p5_weights).median(),'ranks')],
 method="Chain-level (order-weighted) score = 0.40 x OTIF gap + 0.15 x significance (z of shortfall vs chain target) + 0.20 x recent trend (Jul-Aug OTIF minus Mar-Jun, worse = riskier) + 0.25 x volume share, each min-max scaled 0-100 across the 15 chains. Significance also tested with an exact one-sided binomial test, Holm-adjusted across 15; trend tested with a two-proportion z-test, Holm-adjusted. Robustness: 2000 Dirichlet perturbations of the weights and 300 order-level bootstrap replicates give 5-95% rank ranges. K-means (k=3, seed 42) on standardised gap, trend, volume as a segmentation lens. Tiers: Priority >= 55, Elevated 33-55, Monitor < 33.",
 assumptions=["Weights are a judgement (gap largest, volume second); ranks shown under perturbation","Min-max scaling is relative: a low score means better than peers, not good","Last 2 months = Jul-Aug, first 4 = Mar-Jun as specified"],
 caveats=["Proxy only: no renewal dates, contract values or churn field","All chains miss target, so significance adds little discrimination","Rank ranges are wide for mid-table chains; only the top and bottom positions are stable","Orders and units only; no revenue weighting"],
 confidence={'level':'medium','reason':'Gap and volume are measured precisely; the weights are a judgement and mid-table ranks move under perturbation'},
 decision_implication="Call the Priority chains first in rank order, with the account-level OTIF gap (Q01) as the script; treat the Elevated chains as the second wave. Ask Key Accounts for renewal dates to re-rank, because timing matters more than this score.",
 tables={'chains':r.reset_index().round(4).astype(object).to_dict('records'),'weights':W})
