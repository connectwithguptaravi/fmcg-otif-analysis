import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, p, t, d = load()
o['late_period']=(o.order_placement_date>='2022-07-01').astype(int)   # last 2 months Jul-Aug vs first 4 Mar-Jun
us=l.groupby('chain').units_short.sum()
rows=[]
for ch,x in o.groupby('chain'):
    n=len(x); s=x.otif.sum(); rate=s/n; tgt=x.otif_target.mean()   # order-weighted (orders as weights)
    # one-sided z test vs account-weighted target mix: sum of Bernoulli with per-order target
    e=x.otif_target.sum(); v=(x.otif_target*(1-x.otif_target)).sum(); z=(s-e)/np.sqrt(v); pv=stats.norm.cdf(z)
    a=x[x.late_period==0]; b=x[x.late_period==1]
    ra,rb=a.otif.mean(),b.otif.mean(); se=np.sqrt(ra*(1-ra)/len(a)+rb*(1-rb)/len(b)); dif=rb-ra
    pt=2*stats.norm.sf(abs(dif/se))
    rows.append(dict(chain=ch, accounts=x.customer_id.nunique(), orders=n, otif=rate, target=tgt, gap_pp=(rate-tgt)*100, z=z, p=pv, trend_pp=dif*100, trend_lo=(dif-1.96*se)*100, trend_hi=(dif+1.96*se)*100, trend_p=pt, n_first4=len(a), n_last2=len(b), volume_share=n/len(o), units_short=int(us[ch])))
R=pd.DataFrame(rows)
R['p_bh']=bh(R.p); R['trend_p_bh']=bh(R.trend_p)
R['otif_ot']=o.groupby('chain').on_time.mean().values; R['otif_if']=o.groupby('chain').in_full.mean().values
# transparent score (0-100): components scaled min-max across chains
def mm(v): v=np.asarray(v,float); return (v-v.min())/(v.max()-v.min())
W={'gap':0.40,'significance':0.15,'trend':0.20,'volume':0.25}
R['s_gap']=mm(-R.gap_pp)                      # bigger shortfall = higher risk
R['s_sig']=mm(-R.z)                           # stronger evidence of shortfall
# trend: deterioration (negative change) = higher risk; only statistically supported moves count fully, others are shrunk by 50%
R['s_trend']=mm(-R.trend_pp)*np.where(R.trend_p<0.05,1.0,0.5)
R['s_vol']=mm(R.volume_share)
R['risk_score']=100*(W['gap']*R.s_gap+W['significance']*R.s_sig+W['trend']*R.s_trend+W['volume']*R.s_vol)
R=R.sort_values('risk_score',ascending=False).reset_index(drop=True); R['rank']=R.index+1
R['tier']=np.where(R['rank']<=5,'Watchlist-1 (call first)',np.where(R['rank']<=10,'Watchlist-2','Monitor'))
# reasons
def reason(r):
    b=[f"OTIF gap {r.gap_pp:.0f}pp (n={r.orders})"]
    b.append(f"trend {r.trend_pp:+.1f}pp (Jul-Aug vs Mar-Jun, p={r.trend_p:.2f})")
    b.append(f"{r.volume_share*100:.1f}% of orders")
    return '; '.join(b)
R['reason']=R.apply(reason,axis=1)
# sensitivity: random weights Dirichlet, rank stability
rng=np.random.default_rng(SEED); comps=R[['s_gap','s_sig','s_trend','s_vol']].values; top5_ct=pd.Series(0,index=R.chain); B=2000
for _ in range(B):
    w=rng.dirichlet(np.ones(4)); sc=comps@w; top=R.chain[np.argsort(-sc)[:5]]; top5_ct[top]+=1
R['top5_freq']=R.chain.map(top5_ct/B)
alt=[(0.5,0.1,0.2,0.2),(0.25,0.25,0.25,0.25),(0.6,0,0.2,0.2)]
altrank={str(w):stats.spearmanr(R.risk_score, comps@np.array(w)).statistic for w in alt}
print(R[['rank','chain','orders','otif','gap_pp','trend_pp','trend_p','volume_share','risk_score','top5_freq']].round(3).to_string()); print(altrank)
# network-level trend for context
tr_net=o.groupby('late_period').otif.mean()
n_trend_sig=int((R.trend_p<0.05).sum()); n_det=int(((R.trend_p<0.05)&(R.trend_pp<0)).sum())
top=R.head(5)
w=R[R.trend_pp<0].sort_values('trend_p').iloc[0]
save('q11',
 answer=(f"All 15 chains are below target and statistically so (max BH-adjusted p={R.p_bh.max():.2g}), so the watchlist is set by size of gap, direction of travel and volume. Top 5 by risk score: {', '.join(f'{r.chain} ({r.risk_score:.0f})' for r in top.itertuples())}. "
         f"Recent trend is mostly flat: only {n_trend_sig} of 15 chains show a significant Jul-Aug vs Mar-Jun OTIF change ({n_det} worsening); network {tr_net[0]*100:.1f}% -> {tr_net[1]*100:.1f}%; the sharpest deterioration is {w.chain} ({w.trend_pp:+.1f}pp, p={w.trend_p:.2f}, rank {int(w['rank'])}), worth a watch but not proven. "
         f"Call the Watchlist-1 chains first. The score is a transparent proxy of service risk, not evidence of churn or renewal intent."),
 key_numbers=[kn('Chains scored',len(R),'chains'),kn('Chains significantly below target (BH q<0.05)',int((R.p_bh<0.05).sum()),'of 15'),kn('Chains with significant trend (last 2 vs first 4 months)',n_trend_sig,'of 15'),kn('Chains significantly worsening',n_det,'of 15'),kn('Network OTIF first 4 months',tr_net[0],'fraction','Mar-Jun 2022'),kn('Network OTIF last 2 months',tr_net[1],'fraction','Jul-Aug 2022')]+[kn(f'Risk score rank {r.rank}: {r.chain}',r.risk_score,'score 0-100') for r in top.itertuples()]+[kn('Top-5 membership frequency under random weights (rank 1 chain)',R.top5_freq.iloc[0],'fraction')],
 method=f"Per chain (orders pooled over its accounts): OTIF vs order-weighted own target; one-sided z-test of shortfall (per-order target variance), BH across 15 chains; trend = OTIF Jul-Aug minus Mar-Jun with two-proportion z CI/p; volume share = share of orders. Score = 100 x [0.40 x gap + 0.15 x significance (z) + 0.20 x trend + 0.25 x volume], each min-max scaled over the 15 chains; trend component halved when the change is not significant (p>=0.05). Weights stability checked with 2,000 Dirichlet random weight draws (seed 42) and three alternative weight sets.",
 assumptions=["Weights are a judgement: gap 40%, significance 15%, trend 20%, volume 25%","Last 2 months vs first 4 months as specified by the board","Volume share is proxy for commercial weight (no revenue data)"],
 caveats=["Proxy for renewal risk, not churn proof: no renewal, contract date or revenue fields","All chains are significantly below target, so significance adds little discrimination","Chain trends rest on 2 months (~170-420 orders per chain) so most are not significant","Min-max scaling makes scores relative within these 15 chains"],
 confidence={'level':'medium','reason':f"Gap and volume are measured precisely; ranking inside the top 10 is sensitive to weights (rank correlation vs alternatives {min(altrank.values()):.2f}-{max(altrank.values()):.2f}), and the trend component is mostly noise."},
 decision_implication="Director calls: take Watchlist-1 chains first, with the OTIF gap and units short quoted per chain; use the table to sequence recovery plans before renewal dates (dates not in the data).",
 tables={'chains_ranked':R.drop(columns=['reason']).round(5).to_dict('records'),'watchlist':R.head(10)[['rank','chain','risk_score','tier','reason']].round(3).to_dict('records'),'weights':W,'alt_weight_rank_corr':altrank})
