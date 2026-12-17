import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
o, l, c, t, d = load()
o['late_period'] = o.order_placement_date >= '2022-07-01'      # last 2 months (Jul-Aug) vs first 4 (Mar-Jun)
# account-level Holm-significance on OTIF (as in Q02)
acc = o.groupby('customer_id').agg(chain=('chain', 'first'), n=('otif', 'size'), k=('otif', 'sum'), tg=('otif_target', 'first'))
acc['p'] = [stats.binomtest(int(r.k), int(r.n), r.tg, alternative='less').pvalue for r in acc.itertuples()]
acc['sig'] = holm(acc.p.values) < 0.05
W = {'gap': 0.50, 'trend': 0.25, 'volume': 0.25}   # round 1: constant significance component (1.0 for every chain) removed; remaining 40/20/20 weights rescaled pro rata to sum to 1
TIE_TOL = 2.0   # score points; adjacent chains closer than this are treated as tied and sequenced on volume
rows = []
for ch, g in o.groupby('chain'):
    n = len(g); k = g.otif.sum(); tgt = g.otif_target.mean()
    early = g[~g.late_period]; late = g[g.late_period]
    pe, pl = early.otif.mean(), late.otif.mean(); ne, nl = len(early), len(late)
    se = np.sqrt(pe * (1 - pe) / ne + pl * (1 - pl) / nl); z = (pl - pe) / se
    pz = 2 * stats.norm.sf(abs(z))
    # chain-level one-sided z for shortfall vs order-weighted target
    zt = (k / n - tgt) / np.sqrt(tgt * (1 - tgt) / n)
    a = acc[acc.chain == ch]
    lo, hi = wilson(k, n)
    rows.append({'chain': ch, 'accounts': len(a), 'orders': n, 'volume_share': n / len(o), 'otif': k / n, 'otif_ci_lo': float(lo), 'otif_ci_hi': float(hi), 'target': tgt, 'gap_pp': 100 * (k / n - tgt), 'gap_z': zt,
                 'accounts_sig_below': int(a.sig.sum()), 'share_accounts_sig': a.sig.mean(), 'early_otif_Mar_Jun': pe, 'late_otif_Jul_Aug': pl, 'trend_pp': 100 * (pl - pe), 'trend_p': pz, 'trend_ci_lo_pp': 100 * (pl - pe - 1.96 * se), 'trend_ci_hi_pp': 100 * (pl - pe + 1.96 * se)})
C = pd.DataFrame(rows)
def mm(x):
    x = np.asarray(x, float); r = x.max() - x.min()
    return np.full_like(x, 0.5) if r == 0 else (x - x.min()) / r
# risk components, each 0-1, higher = riskier
C['c_gap'] = mm(-C.gap_pp)                           # larger shortfall -> riskier
C['c_trend'] = mm(-C.trend_pp)                       # worsening -> riskier
C['c_volume'] = mm(C.volume_share)                   # bigger chain -> bigger exposure
def score(df, w): return 100 * (w['gap'] * df.c_gap + w['trend'] * df.c_trend + w['volume'] * df.c_volume)
C['risk_score'] = score(C, W)
C['rank'] = C.risk_score.rank(ascending=False, method='min').astype(int)
C = C.sort_values('risk_score', ascending=False).reset_index(drop=True)
# tie rule: adjacent chains within TIE_TOL score points form a tie group; within a group, sequence on volume share (larger first)
gid, top, cur = [], None, -1
for sc_ in C.risk_score:          # a chain joins the current group only if within TIE_TOL of the group's highest score (no chaining)
    if top is None or top - sc_ > TIE_TOL: cur += 1; top = sc_
    gid.append(cur)
C['tie_group'] = gid
C['group_size'] = C.groupby('tie_group').chain.transform('size')
C = C.sort_values(['tie_group', 'volume_share'], ascending=[True, False]).reset_index(drop=True)
C['call_order'] = np.arange(1, len(C) + 1)
# relative call-order bands (not absolute risk levels): all 15 chains are 28-42 pp under target
C['call_band'] = C.call_order.map(lambda r: 'Call first (1-5)' if r <= 5 else ('Call next (6-10)' if r <= 10 else 'Call last (11-15)'))
# sensitivity 1: random Dirichlet weights (alpha=1) -> rank distribution
rng = np.random.default_rng(SEED)
ws = rng.dirichlet(np.ones(3), 5000); R = np.zeros((5000, len(C)))
for i, w in enumerate(ws):
    sc = 100 * (w[0] * C.c_gap + w[1] * C.c_trend + w[2] * C.c_volume)
    R[i] = sc.rank(ascending=False, method='min').values
C['rank_median_random_w'] = np.median(R, 0); C['rank_p10'] = np.percentile(R, 10, 0); C['rank_p90'] = np.percentile(R, 90, 0)
C['pct_top5_random_w'] = (R <= 5).mean(0)
# sensitivity 2: bootstrap of orders (resample within chain) to see rank stability under sampling noise
bs_rank = np.zeros((300, len(C))); idx = {ch: g.index.values for ch, g in o.groupby('chain')}
for b in range(300):
    rr = []
    for ch in C.chain:
        g = o.loc[rng.choice(idx[ch], len(idx[ch]))]
        e = g[~g.late_period].otif.mean(); lt = g[g.late_period].otif.mean()
        rr.append((g.otif.mean() - g.otif_target.mean(), 100 * (lt - e)))
    rr = np.array(rr); gp = 100 * rr[:, 0]; tr = rr[:, 1]
    sc = 100 * (W['gap'] * mm(-gp) + W['trend'] * mm(-tr) + W['volume'] * C.c_volume.values)
    bs_rank[b] = pd.Series(sc).rank(ascending=False, method='min').values
C['rank_boot_lo'] = np.percentile(bs_rank, 5, 0); C['rank_boot_hi'] = np.percentile(bs_rank, 95, 0); C['pct_top5_boot'] = (bs_rank <= 5).mean(0)
print(C[['chain', 'accounts', 'orders', 'volume_share', 'otif', 'target', 'gap_pp', 'share_accounts_sig', 'trend_pp', 'trend_p', 'risk_score', 'call_order', 'tie_group', 'call_band', 'rank_p10', 'rank_p90', 'pct_top5_boot']].round(3).to_string())
nsig_tr = int((C.trend_p < 0.05).sum())
def reason(r):
    bits = [f"OTIF {pct(r.otif)} vs target {pct(r.target)} (gap {r.gap_pp:.1f} pp)", f"{r.accounts_sig_below}/{r.accounts} accounts significantly below target", f"{100*r.volume_share:.1f}% of orders",
            f"Jul-Aug vs Mar-Jun OTIF {r.trend_pp:+.1f} pp (p={r.trend_p:.2f})"]
    return '; '.join(bits)
C['reason'] = C.apply(reason, axis=1)
watch = C.head(5)
tied_top5 = C.head(5)[C.head(5).group_size > 1]
corr_gap_vol = stats.spearmanr(C.gap_pp, C.volume_share)
save('q11', {
 'answer': f"All 15 chains are scored 0-100 (OTIF gap 50%, trend 25%, volume share 25%; a significance component was removed because every chain has all its accounts significantly below target, so it was a constant). Call order, top five: {'; '.join(f'{r.call_order}. {r.chain} (score {r.risk_score:.0f}, gap {r.gap_pp:.0f} pp, {100*r.volume_share:.1f}% of orders)' for r in watch.itertuples())}. "
           f"{'Tie groups within ' + str(int(TIE_TOL)) + ' score points, sequenced on volume share: ' + '; '.join('places ' + ', '.join(str(x) for x in g.call_order) + ' (' + ', '.join(g.chain) + ')' for _, g in tied_top5.groupby('tie_group')) + '. ' if len(tied_top5) else 'No ties in the top five. '}"
           f"All 15 chains are {-C.gap_pp.max():.0f} pp or more under target, so the bands (call first 1-5, next 6-10, last 11-15) are a relative call order, not absolute risk levels; none is low risk. Every chain is significantly below target, so the ranking is driven by gap size, trend and volume; only {nsig_tr} of 15 chains show a statistically significant trend (Jul-Aug vs Mar-Jun), so trend adds mostly noise. "
           f"Rankings are stable at the top ({int((C.pct_top5_boot.head(5)>0.5).sum())} of the top 5 stay in the top 5 in over half of bootstrap resamples) but mid-table positions are not. This is a renewal-risk proxy from service data, not churn proof: no contract or renewal data exist.",
 'key_numbers': [kn('Chains scored', len(C), 'chains')] + [kn(f'Risk score {r.chain}', r.risk_score, 'score 0-100') for r in C.itertuples()] +
   [kn(f'OTIF gap {r.chain}', r.gap_pp, 'pp') for r in watch.itertuples()] + [kn(f'Trend Jul-Aug vs Mar-Jun {r.chain}', r.trend_pp, 'pp') for r in watch.itertuples()] +
   [kn('Chains with significant trend (p<0.05)', nsig_tr, 'of 15'), kn('Chains with all accounts significantly below OTIF target', int((C.share_accounts_sig == 1).sum()), 'of 15'),
    kn('Spearman gap vs volume share across chains', corr_gap_vol[0], 'rho'), kn('Spearman p', corr_gap_vol[1], 'p-value'), kn('Chains in top-5 tie group', len(tied_top5), 'chains')],
 'method': 'Transparent additive score on 15 chains: 50% OTIF gap (order-weighted chain OTIF minus order-weighted target, min-max scaled across chains), 25% trend (OTIF Jul-Aug minus Mar-Jun, two-proportion z test; worsening = riskier, min-max scaled), 25% volume share (min-max). Score 0-100. Significance of shortfall is not scored: share of accounts significantly below own OTIF target (one-sided exact binomial, Holm over 35 accounts) is 1.0 for all 15 chains. Call order = score order; chains within 2 score points of the next-higher chain are a tie group and sequenced on volume share. Bands are by call order (1-5, 6-10, 11-15), relative only. Sensitivity: 5,000 random weight sets (Dirichlet) and 300 order-level bootstrap resamples per chain to give rank ranges.',
 'assumptions': ['Weights are a judgement (50/25/25: the earlier 40/20/20 non-constant weights rescaled); sensitivity to weights is reported', 'Volume share stands in for revenue exposure (no price data)', 'Recent period (Jul-Aug) is the last 2 months, early = Mar-Jun (4 months), as specified'],
 'caveats': ['Proxy for renewal risk only: no contract, churn or renewal data, so service-driven churn cannot be proven', 'Min-max scaling stretches small differences when chains are similar; see score ranges', 'Trend per chain rests on ~700 late-period orders so has wide CIs; few trends are significant', 'Scores are relative: every chain is about 28 pp or more under target; bands show call order, not absolute risk', 'Chains operate in different numbers of cities (1-3 accounts)'],
 'confidence': {'level': 'medium', 'reason': 'Components are computed rigorously, but the weighting is subjective, differences between chains are modest and the link from service to renewal is unproven.'},
 'decision_implication': f"Order the Director's calls by the watchlist: {', '.join(watch.chain)}; make the call to each with its own gap and volume figure. Where chains tie, call the larger-volume chain first; chains outside the top 5 overlap in rank range and can be called in one wave.",
 'rework_notes': 'Round 1: removed the constant significance component (1.0 for all chains); weights rescaled to 50/25/25; absolute High/Medium/Low tiers replaced by relative call-order bands; ties within 2 score points sequenced on volume share and stated in the answer.',
 'tables': {'chains_scored': C.round(5).to_dict('records'), 'watchlist_reasons': [{'rank': int(r.call_order), 'chain': r.chain, 'score': r.risk_score, 'reason': r.reason} for r in watch.itertuples()], 'weights': W}})
# DAX: Risk score = 100 * (0.5*[Gap scaled] + 0.25*[Trend scaled] + 0.25*[Volume scaled])
