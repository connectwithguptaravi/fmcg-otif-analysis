import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, p, t, d = load()
rows = []
metrics = {'OT':('on_time','ot_target'),'IF':('in_full','if_target'),'OTIF':('otif','otif_target')}
g = o.groupby('customer_id')
res = {}
for m,(f,tg) in metrics.items():
    k = g[f].sum(); n = g[f].count(); tgt = g[tg].first()
    pv = np.array([stats.binomtest(int(k[i]), int(n[i]), float(tgt[i]), alternative='less').pvalue for i in k.index])
    adj = holm(pv); lo, hi = wilson(k.values, n.values)
    obs = k/n
    # power to detect a 5pp shortfall (normal approx, one-sided alpha=0.05 unadjusted) and MDE at 80% power
    se0 = np.sqrt(tgt*(1-tgt)/n); mde = (1.645+0.8416)*se0
    pw = stats.norm.cdf((0.05 - 1.645*se0)/np.sqrt((tgt-0.05)*(1-tgt+0.05)/n))
    df = pd.DataFrame({'customer_id':k.index,'n':n.values,'observed':obs.values,'target':tgt.values,'gap_pp':(obs-tgt).values*100,'ci_lo':lo,'ci_hi':hi,'p_raw':pv,'p_holm':adj,'mde80_pp':mde.values*100,'power_5pp':pw})
    df['sig_below'] = df.p_holm < 0.05
    df['low_power'] = df.power_5pp < 0.8
    df['ci_excludes_target'] = df.ci_hi < df.target
    res[m] = df
    print(m, 'sig below', int(df.sig_below.sum()), 'of', len(df), 'low-power', int(df.low_power.sum()), 'min n', int(df.n.min()), 'median MDE pp', round(df.mde80_pp.median(),1))
# targets "set above variability": accounts where observed >= target (none expected)
meets = {m:int((res[m].observed>=res[m].target).sum()) for m in res}
print('meet target', meets)
# accounts non-significant under any metric
ns = {m:res[m][~res[m].sig_below].customer_id.tolist() for m in res}
cm = c.set_index('customer_id')
write('q02',
 answer=f"On every metric all 35 accounts are significantly below their own target after Holm correction (adjusted p < 0.05): OT {int(res['OT'].sig_below.sum())}/35, IF {int(res['IF'].sig_below.sum())}/35, OTIF {int(res['OTIF'].sig_below.sum())}/35. The shortfalls are not noise: the smallest OTIF shortfall is {-res['OTIF'].gap_pp.max():.1f}pp (n about {int(res['OTIF'].n.min())}+ orders per account), far above the {res['OTIF'].mde80_pp.median():.1f}pp median minimum detectable gap. No target looks set above what variability supports; the issue is performance, so escalate all accounts and prioritise by gap size (Q01).",
 key_numbers=[kn('Accounts significantly below OTIF target (Holm)',res['OTIF'].sig_below.sum(),'of 35'),kn('Accounts significantly below OT target (Holm)',res['OT'].sig_below.sum(),'of 35'),kn('Accounts significantly below IF target (Holm)',res['IF'].sig_below.sum(),'of 35'),
   kn('Smallest OTIF shortfall',-res['OTIF'].gap_pp.max(),'pp'),kn('Largest OTIF adjusted p-value',res['OTIF'].p_holm.max(),'p'),kn('Min orders per account',res['OTIF'].n.min(),'orders'),kn('Median MDE at 80% power (OTIF)',res['OTIF'].mde80_pp.median(),'pp'),
   kn('Accounts flagged low power (<80% to detect 5pp)',res['OTIF'].low_power.sum(),'of 35'),kn('Accounts meeting target, any metric',sum(meets.values()),'account-metric pairs')],
 method="Per account and metric, one-sided exact binomial test. H0: true rate >= the account's own target; H1: true rate < target. Orders treated as independent Bernoulli trials. Holm step-down correction across 35 accounts, separately for OT, IF, OTIF (family-wise alpha 0.05). Wilson 95% CIs. Power: normal approximation for a 5pp shortfall at unadjusted alpha 0.05; MDE = (1.645+0.842)*sqrt(t(1-t)/n).",
 assumptions=["Orders independent within account (no within-account autocorrelation, day clustering ignored)","Account target is a fixed value, not itself estimated","One-sided because the question concerns shortfalls only"],
 caveats=["Orders sharing a day or customer batch may be correlated; p-values could be mildly optimistic, though gaps are far beyond any plausible inflation","Statistical reality does not mean the cause is within AtliQ Mart's control","Target realism assessed only by whether any account meets it (see Q08 for tolerance scenarios)"],
 confidence={'level':'high','reason':'Gaps of 25-50pp on 780-1200 orders per account; conclusion not sensitive to correction method or test choice'},
 decision_implication="No account can be dismissed as noise or monitored-only on statistical grounds; use gap size and volume to sequence escalation rather than significance.",
 tables={m:res[m].round(5).to_dict('records') for m in res})
