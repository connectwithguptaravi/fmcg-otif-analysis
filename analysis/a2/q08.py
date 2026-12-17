import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, p, t, d = load()
l = l.copy()
sc = {}
l['ot_strict']=l.on_time; l['ot_grace']=(l.days_late<=1).astype(int)
l['if_strict']=l.in_full; l['if_tol']=(l.fill_ratio>=0.95).astype(int)
defs={'Strict':('ot_strict','if_strict'),'1-day grace':('ot_grace','if_strict'),'95% fill tolerance':('ot_strict','if_tol'),'Both (1-day grace + 95% fill)':('ot_grace','if_tol')}
tg = o.groupby('customer_id')[['ot_target','if_target','otif_target']].first()
n_orders=len(o); rows=[]; acc_tabs={}
for name,(a,b) in defs.items():
    l['otif_s']=l[a]*l[b]
    og = l.groupby('order_id').agg(ot=(a,'min'), inf=(b,'min'), otif=('otif_s','min')).join(o.set_index('order_id')[['customer_id']])
    ac = og.groupby('customer_id').agg(n=('otif','size'), ot=('ot','mean'), inf=('inf','mean'), otif=('otif','mean')).join(tg)
    ac['otif_gap_pp']=(ac.otif-ac.otif_target)*100
    # meet target: point estimate, and "statistically consistent with target" (upper CI >= target)
    lo,hi = wilson(ac.otif*ac.n, ac.n); ac['otif_hi']=hi
    r=dict(scenario=name, network_OT=og.ot.mean(), network_IF=og.inf.mean(), network_OTIF=og.otif.mean(),
           accounts_meeting_otif=int((ac.otif>=ac.otif_target).sum()), accounts_meeting_ot=int((ac.ot>=ac.ot_target).sum()), accounts_meeting_if=int((ac.inf>=ac.if_target).sum()),
           accounts_meeting_all3=int(((ac.otif>=ac.otif_target)&(ac.ot>=ac.ot_target)&(ac.inf>=ac.if_target)).sum()),
           accounts_otif_ci_reaches_target=int((ac.otif_hi>=ac.otif_target).sum()),
           median_account_gap_pp=ac.otif_gap_pp.median(), min_gap=ac.otif_gap_pp.min(), max_gap=ac.otif_gap_pp.max(),
           otif_recovered_pp=(og.otif.mean()-o.otif.mean())*100, extra_otif_orders=int(og.otif.sum()-o.otif.sum()))
    rows.append(r); acc_tabs[name]=ac.reset_index()
S=pd.DataFrame(rows); print(S.round(4).T)
# severity of failures
f = o[o.otif==0].order_id
lf = l[l.order_id.isin(f)]
# order-level failure classified: failure is "marginal" if every failing line is <=1 day late and >=95% filled
lf = lf.assign(fail_line=(lf.otif==0))
fl = lf[lf.fail_line]
marg_line = ((fl.days_late<=1)&(fl.fill_ratio>=0.95))
ordmarg = marg_line.groupby(fl.order_id).all()
share_marginal_orders = ordmarg.mean()
# line-based: among failed lines, share 1 day late (only failure) and share <5% short
late_lines=l[l.on_time==0]; short_lines=l[l.in_full==0]
sh1 = (late_lines.days_late==1).mean(); sh5=(short_lines.fill_ratio>=0.95).mean()
# failed orders: share whose ONLY failure cause is 1-day-late, <5%-short
fo = o[o.otif==0]
late_only1 = ((fo.on_time==0)&(fo.in_full==1)&(fo.max_days_late==1)).mean()
# order-level: late orders 1 day
ord_late1 = (o[o.on_time==0].max_days_late==1).mean()
# required vs achievable: how much of target gap closed under 'Both'
gap_strict = (o.otif_target.mean()-o.otif.mean())*100
both=S[S.scenario.str.startswith('Both')].iloc[0]; strict=S.iloc[0]
gap_closed = (both.network_OTIF-strict.network_OTIF)/(o.otif_target.mean()-strict.network_OTIF)
# severe share: failures needing >=2 days late or >=20% short
sev = ((fl.days_late>=2)|(fl.fill_ratio<0.8)).groupby(fl.order_id).any().mean()
print(S[['scenario','network_OTIF','accounts_meeting_otif']], share_marginal_orders, sh1, sh5, gap_closed, sev)
save('q08',
 answer=(f"Misses are partly marginal but mostly not: relaxing the definition recovers only part of the gap. Network OTIF is {strict.network_OTIF*100:.1f}% strict, {S.iloc[1].network_OTIF*100:.1f}% with 1-day grace, {S.iloc[2].network_OTIF*100:.1f}% with 95% fill tolerance and {both.network_OTIF*100:.1f}% with both, versus a {o.otif_target.mean()*100:.0f}% target; accounts meeting their own OTIF target go {int(strict.accounts_meeting_otif)} / {int(S.iloc[1].accounts_meeting_otif)} / {int(S.iloc[2].accounts_meeting_otif)} / {int(both.accounts_meeting_otif)} of 35. "
         f"Of late lines {sh1*100:.0f}% are 1 day late; of short lines {sh5*100:.0f}% are under 5% short; only {share_marginal_orders*100:.0f}% of failed orders fail solely by marginal amounts. Keep the strict OTIF definition (even both relaxations together close only {gap_closed*100:.0f}% of the gap to target and leave {35-int(both.accounts_meeting_otif)} of 35 accounts below their own target, so a looser definition would mask the problem without resolving it) but report the tolerant view alongside; targets of ~{o.otif_target.mean()*100:.0f}% are not realistic from the current ~{strict.network_OTIF*100:.0f}% base in the near term, so reset the glide path, not the definition."),
 key_numbers=[kn('Strict OTIF',strict.network_OTIF,'fraction'),kn('OTIF with 1-day grace',S.iloc[1].network_OTIF,'fraction'),kn('OTIF with 95% fill tolerance',S.iloc[2].network_OTIF,'fraction'),kn('OTIF with both',both.network_OTIF,'fraction'),kn('Accounts meeting OTIF target (strict/grace/fill/both)',[int(x) for x in S.accounts_meeting_otif],'of 35'),
   kn('Late lines that are exactly 1 day late',sh1,'fraction'),kn('Short lines under 5% short',sh5,'fraction'),kn('Failed orders where every failing line is marginal',share_marginal_orders,'fraction'),kn('Failed orders with a >=2 day late or <80% filled line',sev,'fraction'),kn('Share of target gap closed under both relaxations',gap_closed,'fraction'),kn('Extra OTIF orders under both',int(both.extra_otif_orders),'orders')],
 method="Scenario recomputation at line grain then order = min of line flags: strict; on time redefined as days_late<=1; in full redefined as fill ratio>=95%; both. Accounts meeting own target counted by point estimate (and by Wilson upper CI reaching target). Marginality computed over failed lines of failed orders.",
 assumptions=["1-day grace means days_late<=1 counts as on time; 95% fill means delivered/ordered>=0.95 counts as in full","OT and IF targets are held at current values in every scenario (they were set under the strict definition)"],
 caveats=["Customers may not accept relaxed definitions","Scenarios are what-if re-scoring of the same deliveries, not a prediction of behaviour change","Relaxed targets were not provided"],
 confidence={'level':'high','reason':'Deterministic re-scoring of all 57,096 lines; no sampling.'},
 decision_implication="Keep strict OTIF as the contract definition; track the tolerant view as a diagnostic and negotiate a staged target glide path with customers rather than a definitional change.",
 tables={'scenarios':S.round(5).to_dict('records'),'account_detail_both':acc_tabs['Both (1-day grace + 95% fill)'].round(4).to_dict('records')})
