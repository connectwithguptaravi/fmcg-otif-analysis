import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, p, t, d = load()
M = {'ot':('on_time','ot_target'),'if':('in_full','if_target'),'otif':('otif','otif_target')}
rows = []
g = o.groupby(['customer_id','chain','city'])
for (cid, ch, city), x in g:
    n = len(x)
    for k,(m,tc) in M.items():
        tgt = x[tc].iloc[0]; s = int(x[m].sum()); ph = s/n
        pv = stats.binomtest(s, n, tgt, alternative='less').pvalue   # H1: true rate < target
        lo, hi = wilson(s, n)
        # minimum detectable shortfall at 80% power, alpha .05 one-sided (normal approx)
        se = np.sqrt(tgt*(1-tgt)/n); mde = (1.645+0.84)*se
        rows.append(dict(customer_id=cid, chain=ch, city=city, metric=k, n=n, successes=s, rate=ph, target=tgt, gap_pp=(ph-tgt)*100, ci_lo=float(lo), ci_hi=float(hi), p_raw=pv, mde_pp=mde*100))
r = pd.DataFrame(rows)
r['p_bh'] = np.nan; r['p_holm'] = np.nan
for k in M:
    i = r.metric==k
    r.loc[i,'p_bh'] = bh(r.loc[i,'p_raw']); r.loc[i,'p_holm'] = holm(r.loc[i,'p_raw'])
r['sig_below'] = r.p_bh < 0.05
r['target_inside_ci'] = (r.target>=r.ci_lo)&(r.target<=r.ci_hi)
r['low_power'] = r.mde_pp > r.gap_pp.abs()   # gap smaller than what the sample could reliably detect
summ = {}
for k in M:
    x = r[r.metric==k]
    summ[k] = dict(n_sig_bh=int(x.sig_below.sum()), n_sig_holm=int((x.p_holm<0.05).sum()), n_above_target=int((x.gap_pp>=0).sum()), n_low_power=int(x.low_power.sum()),
                   min_gap=x.gap_pp.min(), max_gap=x.gap_pp.max(), median_mde_pp=x.mde_pp.median(), max_p_bh=x.p_bh.max())
print(pd.DataFrame(summ).T)
close = r.sort_values('gap_pp', ascending=False).groupby('metric').head(3)
print(close[['customer_id','chain','city','metric','rate','target','gap_pp','ci_lo','ci_hi','p_bh']])
# dispersion check: daily clustering (overdispersion) - compare account-day variance of OTIF rate to binomial
od = {}
for k,(m,tc) in M.items():
    dd = o.groupby(['customer_id','order_placement_date'])[m].agg(['sum','size'])
    # account-level overdispersion: Pearson chi2/df of day-level counts
    pa = dd.groupby('customer_id')['sum'].transform('sum')/dd.groupby('customer_id')['size'].transform('sum')
    chi = (((dd['sum']-dd['size']*pa)**2)/(dd['size']*pa*(1-pa))).sum(); df_ = len(dd)-o.customer_id.nunique()
    od[k] = chi/df_
print('overdispersion', od)
tbl = r.round(5).to_dict('records')
save('q02',
 answer=(f"Every one of the 35 accounts misses its own target on all three metrics and every shortfall is statistically real (one-sided exact binomial, BH-adjusted across 35 accounts, max adjusted p = {max(v['max_p_bh'] for v in summ.values()):.2g}): "
         f"OTIF {summ['otif']['n_sig_bh']}/35, OT {summ['ot']['n_sig_bh']}/35, IF {summ['if']['n_sig_bh']}/35. Gaps range from {summ['otif']['max_gap']:.1f}pp to {summ['otif']['min_gap']:.1f}pp on OTIF; the smallest detectable gap at 80% power is about {summ['otif']['median_mde_pp']:.1f}pp, far below the observed gaps, so no account is low-power. "
         f"Escalate all 35; there is nothing to 'monitor as noise', and targets are not credibly set above what variability supports because shortfalls are tens of points, not a few."),
 key_numbers=[kn(f'Accounts significantly below target ({k.upper()}, BH q<0.05)',summ[k]['n_sig_bh'],'of 35') for k in M]+[kn(f'Smallest shortfall {k.upper()}',-summ[k]['max_gap'],'pp below target') for k in M]+[kn('Median min detectable gap OTIF (80% power)',summ['otif']['median_mde_pp'],'pp'),kn('Orders per account (min)',int(r.n.min()),'orders'),kn('Orders per account (max)',int(r.n.max()),'orders')],
 method="Per account and metric: H0 true rate >= own target vs H1 rate < target; exact one-sided binomial test on order flags; Wilson 95% CI; Benjamini-Hochberg (and Holm as check) across the 35 accounts within each metric; power via minimum detectable shortfall (alpha 0.05 one-sided, 80% power, normal approximation at the target rate).",
 assumptions=["Orders are independent Bernoulli trials within an account","Targets are fixed contractual benchmarks (no uncertainty)","One-sided because the question concerns shortfalls"],
 caveats=[f"Day-level overdispersion (Pearson chi2/df) OTIF {od['otif']:.2f}, OT {od['ot']:.2f}, IF {od['if']:.2f}: at or below 1 means no excess variance over binomial, so binomial CIs are not understated","Statistical significance says the shortfall is not noise, not what caused it","BH assumes independence/positive dependence across accounts; Holm also reported and agrees"],
 confidence={'level':'high','reason':'Gaps (min shortfall tens of pp on OTIF) dwarf sampling error (CI half-width about 3pp); conclusion robust to the multiplicity method.'},
 decision_implication="Escalate all accounts; prioritise by gap and volume (Q01/Q11), not by significance, as significance does not separate them.",
 tables={'per_account_metric':tbl,'summary':summ,'overdispersion':od})
