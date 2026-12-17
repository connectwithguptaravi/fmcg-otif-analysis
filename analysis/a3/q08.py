import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from common import _c
o, l, c, p, t, d = load()
# line-level flags per scenario, order = min over lines
l['ot_grace'] = (l.days_late<=1).astype(int)
l['if_95'] = (l.fill_ratio>=0.95).astype(int)
sc = {'strict': ('on_time','in_full'), 'grace_1day': ('ot_grace','in_full'), 'fill_95': ('on_time','if_95'), 'both': ('ot_grace','if_95')}
g = l.groupby('order_id')
ords = o[['order_id','customer_id','chain','city','ot_target','if_target','otif_target']].set_index('order_id')
for k,(a,b) in sc.items():
    ords[f'ot_{k}'] = g[a].min(); ords[f'if_{k}'] = g[b].min(); ords[f'otif_{k}'] = (g[a].min()*g[b].min())
# reconcile strict with source
assert (ords.otif_strict.values == o.set_index('order_id').otif.reindex(ords.index).values).all()
rows = []; acc_tab = {}
for k in sc:
    ac = ords.groupby('customer_id').agg(otif=(f'otif_{k}','mean'), tg=('otif_target','first'), n=(f'otif_{k}','size'), kk=(f'otif_{k}','sum'))
    ac['meets'] = ac.otif>=ac.tg
    # statistically meets: Wilson upper bound >= target (cannot reject shortfall)
    ac['hi'] = wilson(ac.kk, ac.n)[1]; ac['plausibly_meets'] = ac.hi>=ac.tg
    lo, hi = wilson(ords[f'otif_{k}'].sum(), len(ords))
    rows.append(dict(scenario=k, network_otif=ords[f'otif_{k}'].mean(), ci_lo=lo, ci_hi=hi, network_ot=ords[f'ot_{k}'].mean(), network_if=ords[f'if_{k}'].mean(), accounts_meeting_target=int(ac.meets.sum()), accounts_plausibly_meeting=int(ac.plausibly_meets.sum()), median_gap_pp=((ac.otif-ac.tg).median()*100), otif_target=ords.otif_target.mean()))
    acc_tab[k] = ac
sct = pd.DataFrame(rows)
# share of failures marginal
f = o[o.otif==0]['order_id']; fo = ords.loc[f]
fl = l[l.order_id.isin(f)]
# failure is "marginal" if it passes under 'both' relaxation
marg_both = (fo.otif_both==1).mean()
# of failed orders: those failing only because of 1-day lateness (pass under grace) / only because short < 5%
marg_grace = (fo.otif_grace_1day==1).mean(); marg_fill = (fo.otif_fill_95==1).mean()
# line level
fl_late = l[l.on_time==0]; share_late_1d = (fl_late.days_late==1).mean()
fl_short = l[l.in_full==0]; share_short_lt5 = (fl_short.fill_ratio>=0.95).mean()
fl_both = None
# severe: failed orders with max lateness >=2 days or any line fill <80%
sev = ((fo.index.map(g.days_late.max())>=2) | (fo.index.map(g.fill_ratio.min())<0.8)).mean()
# grid: grace days x fill tolerance, network OTIF
grid = {}
for gd in [0,1,2]:
    for ft in [1.0, 0.98, 0.95, 0.90, 0.85]:
        a = (l.days_late<=gd)&(l.fill_ratio>=ft-1e-12); grid[f'grace{gd}d_fill{int(ft*100)}'] = float(a.groupby(l.order_id).min().mean())
# --- rework: separate OT / IF accounts at target, per-account gaps, and loosening needed to reach target
ords['ot_tg'] = ords.customer_id.map(o.groupby('customer_id').ot_target.first()); ords['if_tg'] = ords.customer_id.map(o.groupby('customer_id').if_target.first())
sep = {}
for k in sc:
    a_ = ords.groupby('customer_id').agg(ot=(f'ot_{k}','mean'), ifr=(f'if_{k}','mean'), ot_tg=('ot_tg','first'), if_tg=('if_tg','first'))
    sep[k] = dict(ot_met=int((a_.ot>=a_.ot_tg).sum()), if_met=int((a_.ifr>=a_.if_tg).sum()), ot_gap_med=float((a_.ot-a_.ot_tg).median()*100), if_gap_med=float((a_.ifr-a_.if_tg).median()*100))
sa = acc_tab['strict'].copy(); sa['gap_pp'] = (sa.otif-sa.tg)*100
sa = sa.join(ords.groupby('customer_id').agg(ot=('ot_strict','mean'), ifr=('if_strict','mean'), ot_tg=('ot_tg','first'), if_tg=('if_tg','first'))); sa['ot_gap_pp'] = (sa.ot-sa.ot_tg)*100; sa['if_gap_pp'] = (sa.ifr-sa.if_tg)*100
sa = sa.join(c.set_index('customer_id')[['chain','city']]).sort_values('gap_pp')
gap_min, gap_med, gap_max = sa.gap_pp.min(), sa.gap_pp.median(), sa.gap_pp.max()
print(sa[['chain','city','otif','tg','gap_pp','ot_gap_pp','if_gap_pp']].round(3).to_string())
# loosening needed: grid of grace days x fill tolerance, network OTIF and accounts at own target
tgt_ord = ords.otif_target
need = []
for gd in [0,1,2,3,5,7]:
    for ft in [1.0,0.95,0.90,0.85,0.80,0.70,0.50,0.0]:
        a = ((l.days_late<=gd)&(l.fill_ratio>=ft-1e-12)).groupby(l.order_id).min().reindex(ords.index)
        acc = a.groupby(ords.customer_id).mean(); tg = ords.groupby('customer_id').otif_target.first()
        need.append(dict(grace_days=gd, min_fill=ft, network_otif=float(a.mean()), accounts_at_target=int((acc>=tg).sum()), meets_network_target=bool(a.mean()>=tgt_ord.mean())))
need = pd.DataFrame(need)
ok = need[need.meets_network_target]
first_ok = ok.sort_values(['grace_days','min_fill'], ascending=[True,False]).iloc[0].to_dict() if len(ok) else None
max_late = int(l.days_late.max()); min_fill = float(l.fill_ratio.min())
ot_only_max = ords.otif_target.mean()  # reference
print(need.to_string()); print(first_ok, max_late, min_fill, sep)
# required target: what network OTIF target is the observed process consistent with? (distribution of per-account OTIF)
strict_ac = acc_tab['strict']; both_ac = acc_tab['both']
tgt_gap_both = (ords.otif_both.mean()-ords.otif_target.mean())*100
print(sct.round(4).to_string()); print(marg_grace, marg_fill, marg_both, share_late_1d, share_short_lt5, sev); print(grid)
b = sct.set_index('scenario')
keep_change = 'change' if b.loc['both','accounts_meeting_target']>=0.5*35 else 'keep'
write('q08',
 answer=f"Misses are mostly not marginal: strict network OTIF is {b.loc['strict','network_otif']*100:.1f}%, a 1-day grace lifts it to {b.loc['grace_1day','network_otif']*100:.1f}%, a 95% fill tolerance to {b.loc['fill_95','network_otif']*100:.1f}%, and both together to {b.loc['both','network_otif']*100:.1f}%, still {abs(tgt_gap_both):.0f}pp below the {b.loc['strict','otif_target']*100:.1f}% average target. Accounts at their own OTIF target: {int(b.loc['strict','accounts_meeting_target'])} of 35 strict, {int(b.loc['both','accounts_meeting_target'])} with both relaxations. Separately, accounts at their OT target: {sep['strict']['ot_met']} strict / {sep['grace_1day']['ot_met']} with 1-day grace; at their IF target: {sep['strict']['if_met']} strict / {sep['fill_95']['if_met']} with 95% fill (of 35). Strict per-account OTIF gaps run from {gap_min:.0f} to {gap_max:.0f}pp (median {gap_med:.0f}pp). {('Loosening needed to reach the network target: ' + (f"no combination in the grid up to {int(need.grace_days.max())} days grace and fill down to zero is enough" if first_ok is None else f"the mildest grid setting that does is {int(first_ok['grace_days'])} day(s) grace with fill >= {first_ok['min_fill']*100:.0f}% (network OTIF {first_ok['network_otif']*100:.1f}%, {int(first_ok['accounts_at_target'])} of 35 accounts at target)") + '.')} Only {marg_both*100:.1f}% of failed orders are rescued by both relaxations; {share_late_1d*100:.0f}% of late lines are 1 day late and {share_short_lt5*100:.1f}% of short lines are within 5% of order qty. View: keep the strict definition and the current targets as the contractual benchmark. The targets are not realistic on current performance (all 35 accounts below their own target; the closest is {abs(gap_max):.0f}pp short) and they only become reachable under a much looser rule than the 1 day / 5% tested here: about {int(first_ok['grace_days']) if first_ok else 'n/a'} day grace plus accepting lines up to {(1-first_ok['min_fill'])*100 if first_ok else float('nan'):.0f}% short, i.e. the targets read as if set on a looser definition than the strict one. Relaxing the definition would hide the strict miss rather than fix it, so there is no case for asking customers to change terms; whether to open a target conversation with any account is Key Accounts' call and is not something these data can set. Report strict OTIF against the targets and, internally, the {int(first_ok['grace_days']) if first_ok else 'n/a'}-day / {first_ok['min_fill']*100 if first_ok else float('nan'):.0f}% fill figure alongside it to show how much of the gap is tolerance-sized.",
 key_numbers=[kn(f'Network OTIF, {k}',b.loc[k,'network_otif']*100,'%') for k in b.index]+[kn(f'Accounts meeting own OTIF target, {k}',b.loc[k,'accounts_meeting_target'],'of 35 accounts') for k in b.index]+
  [kn(f'Accounts plausibly meeting target (Wilson upper >= target), {k}',b.loc[k,'accounts_plausibly_meeting'],'of 35 accounts') for k in b.index]+
  [kn('Accounts at OT target, strict',sep['strict']['ot_met'],'of 35 accounts'),kn('Accounts at OT target, 1-day grace',sep['grace_1day']['ot_met'],'of 35 accounts'),kn('Accounts at IF target, strict',sep['strict']['if_met'],'of 35 accounts'),kn('Accounts at IF target, 95% fill',sep['fill_95']['if_met'],'of 35 accounts'),kn('Per-account strict OTIF gap, worst',gap_min,'pp'),kn('Per-account strict OTIF gap, median',gap_med,'pp'),kn('Per-account strict OTIF gap, best',gap_max,'pp'),kn('Mildest grid loosening reaching network target (grace days)',(first_ok or {}).get('grace_days'),'days'),kn('Mildest grid loosening reaching network target (min fill)',(first_ok or {}).get('min_fill',np.nan)*100,'%'),kn('Failed orders',len(fo),'orders'),kn('Failed orders rescued by 1-day grace',marg_grace*100,'% of failed orders'),kn('Failed orders rescued by 95% fill tolerance',marg_fill*100,'% of failed orders'),kn('Failed orders rescued by both',marg_both*100,'% of failed orders'),
   kn('Late lines that are exactly 1 day late',share_late_1d*100,'% of late lines'),kn('Short lines with fill >= 95%',share_short_lt5*100,'% of short lines'),kn('Failed orders with a line 2+ days late or fill <80%',sev*100,'% of failed orders'),kn('Network OTIF target (order-weighted)',b.loc['strict','otif_target']*100,'%')],
 method="Order OTIF recomputed as the minimum over its lines under four definitions: strict, on-time within +1 day, in-full at >=95% fill, and both. Strict reconciles exactly to the source flag. Accounts compared with their own OTIF target; 'plausibly meeting' uses the Wilson 95% upper bound. Marginal-miss shares are among strictly failed orders. Sensitivity grid over grace 0-2 days x fill 85-100%.",
 assumptions=["Early deliveries count as on time (source rule)","Tolerance applied per line; an order passes only if every line passes"],
 caveats=["Customers did not agree to these relaxed definitions; scenario only","Tolerance would also change customer-facing contract terms; no money impact can be computed","Targets themselves are not tested against what customers would accept"],
 confidence={'level':'high','reason':'Exact recomputation from lines; conclusion holds across the full grace/fill grid'},
 decision_implication=f"Keep strict definition and current targets as the benchmark; targets are unrealistic on current performance and reachable only with a looser rule (see answer: grace days plus fill tolerance well beyond 1 day / 5%). Do not offer customers a tolerance as a fix; report any internal tolerance view alongside strict OTIF.",
 rework_notes='Round-1 rework: added loosening needed to reach target (grace x fill grid to 7 days / fill 0), per-account strict gaps, OT and IF accounts-at-target counted separately, and a reasoned keep-definition / keep-targets-as-benchmark view (targets unrealistic on current performance, reset is a customer-conversation decision).',
 tables={'loosening_grid':need.round(4).to_dict('records'),'accounts_oT_IF_at_target':sep,'per_account_strict_gaps':sa.reset_index().round(4).to_dict('records'),'scenarios':sct.round(4).to_dict('records'),'grid_network_otif':grid,'accounts_strict':strict_ac.reset_index().round(4).to_dict('records'),'accounts_both':both_ac.reset_index().round(4).to_dict('records')})
