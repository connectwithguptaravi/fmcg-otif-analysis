"""Stage 7 charts (Analyst 3). Reads data/clean + approved JSONs (decisions.md). Run from project root."""
import json, numpy as np, pandas as pd, plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import beta
OUT = 'charts'
o = pd.read_csv('data/clean/orders.csv', parse_dates=['order_placement_date', 'month'])
l = pd.read_csv('data/clean/order_lines.csv', parse_dates=['order_placement_date', 'month', 'agreed_delivery_date', 'actual_delivery_date'])
J = lambda a, q: json.load(open(f'analysis/{a}/q{q:02d}.json'))
B1, OR, AQ, CRIT, GOOD, INK, INK2, GRID = '#257de0', '#f47230', '#00b894', '#dc3c3d', '#0aac23', '#191919', '#666666', '#e6e6e6'
SRC = 'Source: AtliQ Mart fact_order_lines / fact_orders_aggregate, orders placed 1 Mar-30 Aug 2022.'
FIG = {}

def style(f, title, sub, foot, h=520, w=1000, bshift=72):
    import textwrap; sub = '<br>'.join(textwrap.wrap(sub, int(w/7.2)))
    f.update_layout(title=dict(text=f'<b>{title}</b><br><span style="font-size:13px;color:{INK2}">{sub}</span>', x=0.01, xanchor='left', y=1 - 22/h, yref='container', yanchor='top'),
                    template='plotly_white', font=dict(family='Inter, Segoe UI, Arial', size=13, color=INK), height=h, width=w,
                    margin=dict(l=70, r=40, t=135, b=bshift+38), paper_bgcolor='white', plot_bgcolor='white',
                    hoverlabel=dict(bgcolor='white', font_size=12))
    f.add_annotation(text=f'{foot} {SRC}', xref='paper', yref='paper', x=0, y=0, yshift=-bshift, yanchor='top', showarrow=False, xanchor='left',
                     font=dict(size=10, color=INK2), align='left')
    f.update_xaxes(gridcolor=GRID, zerolinecolor=GRID); f.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return f

def save(f, name):
    FIG[name] = f
    f.write_html(f'{OUT}/{name}.html', include_plotlyjs='cdn'); f.write_image(f'{OUT}/{name}.png', scale=2)

# ---------- Q01a bullet: account OTIF vs own target ----------
acc = pd.DataFrame(J('a2', 1)['tables']['accounts_ranked_by_otif_gap'])
acc['label'] = acc.chain + ' · ' + acc.city
acc = acc.sort_values('otif_gap_pp', ascending=False)
f = go.Figure()
f.add_bar(y=acc.label, x=acc.otif_target * 100, orientation='h', marker_color='#e3e3e3', name='Own OTIF target', width=0.8,
          hovertemplate='%{y}<br>Target %{x:.0f}%<extra></extra>')
cols = acc.rag.map({'Red': CRIT, 'Amber': '#f18a59', 'Yellow': '#fbb315', 'Green': GOOD})
f.add_bar(y=acc.label, x=acc.otif * 100, orientation='h', marker_color=cols, name='Actual OTIF (colour = tier)', width=0.38,
          customdata=np.c_[acc.otif_gap_pp, acc.orders, acc.rag], hovertemplate='%{y}<br>Actual %{x:.1f}%<br>Gap %{customdata[0]:.1f} pp<br>%{customdata[1]} orders · %{customdata[2]}<extra></extra>')
f.update_layout(barmode='overlay', legend=dict(orientation='h', y=1.02, x=0.0, yanchor='bottom'))
f.update_xaxes(title='OTIF % (orders delivered on time and in full)', range=[0, 80]); f.update_yaxes(tickfont=dict(size=10))
style(f, 'All 35 accounts miss their own OTIF target, by 25 to 53 points',
      'Bullet: grey bar = account target, coloured bar = actual. Tiers: Red worse than -40 pp (10), Amber -30 to -40 pp (15), Yellow 0 to -30 pp (10), Green at target (0).',
      'Q01 (a2).', h=900)
save(f, 'q01_account_bullet')

# ---------- Q01b heatmap: account x metric gap to target (the U5 matrix) ----------
g = o.groupby(['chain', 'city', 'customer_id']).agg(OT=('on_time', 'mean'), IF=('in_full', 'mean'), OTIF=('otif', 'mean'),
        ot_t=('ot_target', 'first'), if_t=('if_target', 'first'), otif_t=('otif_target', 'first')).reset_index()
lg = l.groupby('customer_id').agg(LIFR=('in_full', 'mean'), d=('delivered_qty', 'sum'), q=('order_qty', 'sum'))
g = g.join(lg, on='customer_id'); g['VOFR'] = g.d / g.q
gap = pd.DataFrame({'OTIF': (g.OTIF - g.otif_t) * 100, 'On time': (g.OT - g.ot_t) * 100, 'In full': (g.IF - g.if_t) * 100})
g['label'] = g.chain + ' · ' + g.city; g = g.assign(**{c: gap[c] for c in gap}).sort_values('OTIF')
txt = np.c_[g.OTIF, g['On time'], g['In full']]
f = go.Figure(go.Heatmap(z=g[['OTIF', 'On time', 'In full']].values, x=['OTIF gap', 'On-time gap', 'In-full gap'], y=g.label,
    colorscale=[[0, '#a52a2b'], [0.5, '#f4b2b2'], [1, '#efefef']], zmin=-55, zmax=0, text=np.round(txt, 0), texttemplate='%{text:.0f}',
    textfont=dict(size=10), xgap=2, ygap=2, colorbar=dict(title='pp vs<br>target'),
    hovertemplate='%{y}<br>%{x}: %{z:.1f} pp<extra></extra>'))
f.update_yaxes(autorange='reversed', tickfont=dict(size=10))
style(f, 'The worst accounts fail for different reasons: some are late, others are short',
      'Gap to own target, pp. Lateness-led (5 accounts, e.g. Lotus Mart, Coolblue): OT gap about -48, IF -12. Shortage-led (7, e.g. Info Stores Surat, Vijay Vadodara): IF about -46. Other 23: about -17 / -19.', 'Q01 (a2), U5 matrix.', h=900, w=800)
save(f, 'q01_gap_heatmap')

# ---------- Q02 forest plot ----------
gg = o.groupby(['chain', 'city']).agg(k=('otif', 'sum'), n=('otif', 'size'), t=('otif_target', 'first')).reset_index()
gg['p'] = gg.k / gg.n; gg['lo'] = beta.ppf(0.025, gg.k, gg.n - gg.k + 1); gg['hi'] = beta.ppf(0.975, gg.k + 1, gg.n - gg.k)
gg['label'] = gg.chain + ' · ' + gg.city; gg = gg.sort_values('p')
f = go.Figure()
f.add_scatter(x=gg.t * 100, y=gg.label, mode='markers', marker=dict(symbol='line-ns-open', size=14, color=INK, line=dict(width=2)), name='Own target',
              hovertemplate='%{y}<br>Target %{x:.0f}%<extra></extra>')
f.add_scatter(x=gg.p * 100, y=gg.label, mode='markers', marker=dict(size=8, color=B1, line=dict(color='white', width=2)), name='Actual OTIF with 95% CI',
              error_x=dict(type='data', symmetric=False, array=(gg.hi - gg.p) * 100, arrayminus=(gg.p - gg.lo) * 100, color=B1, thickness=2, width=0),
              customdata=np.c_[gg.lo * 100, gg.hi * 100, gg.n], hovertemplate='%{y}<br>OTIF %{x:.1f}% (95% CI %{customdata[0]:.1f}-%{customdata[1]:.1f})<br>n=%{customdata[2]} orders<extra></extra>')
f.update_xaxes(title='OTIF %', range=[0, 80]); f.update_yaxes(tickfont=dict(size=10))
f.update_layout(legend=dict(orientation='h', y=1.02, yanchor='bottom'))
k2 = J('a2', 2)['key_numbers']; mdg = [x for x in k2 if 'detectable' in x['name']][0]['value']
style(f, 'Every shortfall is real: no confidence interval comes near its target',
      f'Exact 95% CIs (n = 784-1,219 orders per account). Smallest gap 24.9 pp vs a minimum detectable gap of {mdg:.1f} pp; 35/35 significant after correction.',
      'Q02 (a2): one-sided exact binomial, BH-adjusted.', h=900)
save(f, 'q02_forest_ci')

# ---------- Q03 Sankey ----------
fs = J('a3', 3)['tables']['failure_split']
n_ok = int(o.otif.sum()); lo_ = int(((o.on_time == 0) & (o.in_full == 1)).sum()); so = int(((o.on_time == 1) & (o.in_full == 0)).sum()); bo = int(((o.on_time == 0) & (o.in_full == 0)).sum())
labels = [f'All orders<br>{len(o):,}', f'OTIF<br>{n_ok:,}', f'Failed<br>{lo_+so+bo:,}', f'Late only<br>{lo_:,} ({lo_/(lo_+so+bo):.1%})', f'Short only<br>{so:,} ({so/(lo_+so+bo):.1%})', f'Late and short<br>{bo:,} ({bo/(lo_+so+bo):.1%})']
f = go.Figure(go.Sankey(arrangement='fixed', node=dict(label=labels, pad=22, thickness=18, color=[INK2, GOOD, CRIT, B1, OR, '#6a4ce2'],
        x=[0.01, 0.45, 0.45, 0.99, 0.99, 0.99], y=[0.5, 0.12, 0.65, 0.35, 0.65, 0.92]),
    link=dict(source=[0, 0, 2, 2, 2], target=[1, 2, 3, 4, 5], value=[n_ok, lo_ + so + bo, lo_, so, bo],
              color=['rgba(10,172,35,.25)', 'rgba(220,60,61,.25)', 'rgba(37,125,224,.3)', 'rgba(244,114,48,.3)', 'rgba(106,76,226,.3)'])))
style(f, 'Shortage touches 66% of failed orders, lateness 58%: both levers matter',
      'Fixing shortage alone would add +30.0 pp OTIF, fixing lateness +23.8 pp; the 6.2 pp margin has an account-level 95% CI of -3.0 to +15.2 pp (spans zero).',
      'Q03 (a3).', h=520)
save(f, 'q03_failure_sankey')

# ---------- Q04 Pareto (single % axis) + treemap ----------
sk = l.groupby(['category', 'product_name']).agg(short=('units_short', 'sum'), lifr=('in_full', 'mean'), lines=('in_full', 'size'),
        vofr=('delivered_qty', 'sum')).reset_index()
sk['vofr'] = sk.vofr / l.groupby(['category', 'product_name']).order_qty.sum().values
sk = sk.sort_values('short', ascending=False); sk['share'] = sk.short / sk.short.sum() * 100; sk['cum'] = sk.share.cumsum()
n80 = int((sk.cum < 80).sum() + 1)
f = go.Figure()
f.add_bar(x=sk.product_name, y=sk.share, marker_color=[B1 if i < n80 else '#b6d5f8' for i in range(len(sk))], name='Share of units short',
          customdata=np.c_[sk.short, sk.lifr * 100, sk.vofr * 100], hovertemplate='%{x}<br>%{y:.1f}% of units short (%{customdata[0]:,.0f} units)<br>LIFR %{customdata[1]:.1f}% · VOFR %{customdata[2]:.1f}%<extra></extra>')
f.add_scatter(x=sk.product_name, y=sk.cum, mode='lines+markers', line=dict(color=INK, width=2), marker=dict(size=8, color=INK, line=dict(color='white', width=2)), name='Cumulative share',
              hovertemplate='%{x}<br>Cumulative %{y:.1f}%<extra></extra>')
f.add_hline(y=80, line=dict(color=INK2, dash='dot', width=1), annotation_text='80%', annotation_position='top left')
f.update_yaxes(title='% of 457,779 units short', range=[0, 105]); f.update_xaxes(tickangle=-40)
f.update_layout(legend=dict(orientation='h', y=1.02, yanchor='bottom'))
style(f, f'{n80} of 18 SKUs carry 80% of units short, led by the three Milk packs; this tracks volume, not worse fill',
      'Unit shortfall rate (1 - VOFR) is 3.15-3.64% for every SKU; SKU line-fill spread is only 63.5-68.0% and no SKU is individually separable.', 'Q04 (a2).', h=600, bshift=120)
save(f, 'q04_sku_pareto')
f = go.Figure(go.Treemap(labels=['All SKUs'] + sk.category.unique().tolist() + sk.product_name.tolist(),
    parents=[''] + ['All SKUs'] * sk.category.nunique() + sk.category.tolist(),
    values=[sk.short.sum()] + [sk[sk.category == c].short.sum() for c in sk.category.unique()] + sk.short.tolist(), branchvalues='total',
    marker=dict(colors=[sk.lifr.mean() * 100] * (1 + sk.category.nunique()) + (sk.lifr * 100).tolist(),
                colorscale=[[0, '#1757ac'], [1, '#cce3fd']], cmin=63, cmax=69, colorbar=dict(title='LIFR %'), line=dict(color='white', width=2)),
    texttemplate='<b>%{label}</b><br>%{value:,.0f} units<br>%{percentRoot:.1%}', hovertemplate='%{label}<br>%{value:,.0f} units short<br>%{percentRoot:.1%} of total<extra></extra>'))
style(f, 'Dairy holds 79% of units short; tile colour (LIFR) barely varies across SKUs',
      'Area = units short; colour = line fill rate (darker = lower). Category differences not significant (p = 0.43).', 'Q04 (a2, a1).', h=560)
save(f, 'q04_treemap')

# ---------- Q05 dumbbell small multiples: city actual vs target ----------
cty = o.groupby('city').agg(OT=('on_time', 'mean'), IF=('in_full', 'mean'), OTIF=('otif', 'mean'), OT_t=('ot_target', 'mean'), IF_t=('if_target', 'mean'), OTIF_t=('otif_target', 'mean')).reset_index()
f = make_subplots(rows=1, cols=3, subplot_titles=['OTIF', 'On time', 'In full'], shared_yaxes=True, horizontal_spacing=0.05)
for i, (m, t) in enumerate([('OTIF', 'OTIF_t'), ('OT', 'OT_t'), ('IF', 'IF_t')], 1):
    for _, r in cty.iterrows():
        f.add_scatter(x=[r[m] * 100, r[t] * 100], y=[r.city] * 2, mode='lines', line=dict(color='#cfcfcf', width=2), showlegend=False, hoverinfo='skip', row=1, col=i)
    f.add_scatter(x=cty[m] * 100, y=cty.city, mode='markers', marker=dict(size=12, color=B1, line=dict(color='white', width=2)), name='Actual', showlegend=i == 1, row=1, col=i,
                  hovertemplate='%{y}: actual %{x:.1f}%<extra></extra>')
    f.add_scatter(x=cty[t] * 100, y=cty.city, mode='markers', marker=dict(size=12, color=INK, symbol='line-ns-open', line=dict(width=3)), name='Target (order-weighted)', showlegend=i == 1, row=1, col=i,
                  hovertemplate='%{y}: target %{x:.1f}%<extra></extra>')
    f.update_xaxes(range=[0, 100], title='%', row=1, col=i)
f.update_layout(legend=dict(orientation='h', y=1.08, yanchor='bottom'))
style(f, 'The three cities perform alike, and all are about 36 points below OTIF target',
      'After chain and order-mix adjustment (account-clustered), city effect vs Surat: Ahmedabad OR 1.14 (0.85-1.52), Vadodara 1.11 (0.77-1.59): not detectable.', 'Q05 (a1).', h=420)
save(f, 'q05_city_dumbbell')

# ---------- Q06 fan chart ----------
t6 = J('a3', 6)['tables']; wk = pd.DataFrame(t6['weekly']); wk['wk'] = pd.to_datetime(wk.wk); fc = t6['forecast_12w']
wc = wk[wk.complete == 1]
fx = pd.date_range(wc.wk.max() + pd.Timedelta(days=7), periods=len(fc['mid']), freq='7D')
f = go.Figure()
f.add_scatter(x=list(fx) + list(fx[::-1]), y=[v * 100 for v in fc['high']] + [v * 100 for v in fc['low'][::-1]], fill='toself', fillcolor='rgba(37,125,224,.18)', line=dict(width=0), name='Forecast 95% range', hoverinfo='skip')
f.add_scatter(x=wc.wk, y=wc.OTIF * 100, mode='lines+markers', line=dict(color=B1, width=2), marker=dict(size=8, line=dict(color='white', width=2)), name='Weekly OTIF (complete weeks)',
              customdata=wc.orders, hovertemplate='Week of %{x|%d %b}<br>OTIF %{y:.1f}%<br>%{customdata} orders<extra></extra>')
f.add_scatter(x=fx, y=[v * 100 for v in fc['mid']], mode='lines', line=dict(color=B1, width=2, dash='dash'), name='12-week forecast', hovertemplate='%{x|%d %b}: %{y:.1f}%<extra></extra>')
f.add_scatter(x=list(wc.wk) + list(fx), y=[wc.OTIF_t.mean() * 100] * (len(wc) + len(fx)), mode='lines', line=dict(color=INK, width=2, dash='dot'), name='OTIF target (65.1%)', hoverinfo='skip')
f.update_yaxes(title='OTIF %', range=[0, 75]); f.update_layout(legend=dict(orientation='h', y=1.02, yanchor='bottom'))
style(f, 'OTIF has been flat at about 29% for six months; on trend it never reaches 65%',
      'Slope +0.03 pp/week (95% CI -0.00 to +0.07, p = 0.09), 25 complete weeks. Forecast 29.7% in 12 weeks (27.9-31.9%); 4-week holdout MAPE 1.7%.', 'Q06 (a3).', h=500)
save(f, 'q06_forecast_fan')

# ---------- Q07 line profile by lines per order ----------
o['lines_band'] = o.n_lines.clip(upper=6).astype(str).replace('6', '6+')
bl = o.groupby('lines_band').agg(OT=('on_time', 'mean'), IF=('in_full', 'mean'), OTIF=('otif', 'mean'), n=('otif', 'size')).reset_index()
f = go.Figure()
for m, c in [('OT', B1), ('IF', OR), ('OTIF', INK)]:
    f.add_scatter(x=bl.lines_band, y=bl[m] * 100, mode='lines+markers+text', line=dict(color=c, width=2), marker=dict(size=9, color=c, line=dict(color='white', width=2)),
                  name={'OT': 'On time', 'IF': 'In full', 'OTIF': 'OTIF'}[m], customdata=bl.n,
                  text=[f'{v*100:.0f}%' if i in (0, len(bl) - 1) else '' for i, v in enumerate(bl[m])], textposition='top center',
                  hovertemplate='%{x} lines: %{y:.1f}% (n=%{customdata:,})<extra>' + m + '</extra>')
f.update_xaxes(title='Lines per order', type='category'); f.update_yaxes(title='% of orders', range=[0, 108])
f.update_layout(legend=dict(orientation='h', y=1.02, yanchor='bottom'))
style(f, 'Big orders arrive on time but not in full; single-line orders are the late ones',
      'OTIF peaks at 2-3 lines; harm starts at 4+ lines (failure odds x2.06 vs 1 line, +12.0 pp; 3,037 orders). Lead time, weekday, city: not significant.', 'Q07 (a2); Q10.', h=480)
save(f, 'q07_lines_profile')

# ---------- Q08 waterfall ----------
k8 = {x['name']: x['value'] for x in J('a1', 8)['key_numbers']}
s0, s1, s3 = k8['Strict network OTIF'] * 100, k8['1-day grace OTIF'] * 100, k8['1-day grace + 95% fill OTIF'] * 100
tgt = o.otif_target.mean() * 100
xs8 = ['Strict OTIF', '+ 1-day grace', '+ 95% fill tolerance', 'Relaxed OTIF', 'Remaining gap', 'Target']
base = [0, s0, s1, 0, s3, 0]; val = [s0, s1 - s0, s3 - s1, s3, tgt - s3, tgt]
colr = [INK2, B1, B1, INK2, CRIT, INK]
txt = [f'{s0:.1f}%', f'+{s1-s0:.1f} pp', f'+{s3-s1:.1f} pp', f'{s3:.1f}%', f'{tgt-s3:.1f} pp short', f'{tgt:.1f}%']
f = go.Figure(go.Bar(x=xs8, y=val, base=base, marker_color=colr, text=txt, textposition='outside', width=0.6, hovertemplate='%{x}: %{text}<extra></extra>'))
f.update_yaxes(title='OTIF %', range=[0, 80])
style(f, 'Relaxing the definition recovers only half the gap: misses are severe, not marginal',
      'Even with 1-day grace and 95% fill tolerance, 0 of 35 accounts reach their own OTIF target; only 25.4% of failed orders are recoverable.', 'Q08 (a1).', h=480)
save(f, 'q08_tolerance_waterfall')

# ---------- Q09 scatter: daily volume vs OT ----------
d = o.groupby('order_placement_date').agg(n=('otif', 'size'), OT=('on_time', 'mean'), OTIF=('otif', 'mean')).reset_index()
d['trunc'] = d.order_placement_date >= '2022-08-29'; dh = d[~d.trunc]
b, a = np.polyfit(dh.n, dh.OT * 100, 1); xs = np.linspace(dh.n.min(), dh.n.max(), 20)
r = np.corrcoef(dh.n, dh.OT)[0, 1]
f = go.Figure()
f.add_scatter(x=dh.n, y=dh.OT * 100, mode='markers', marker=dict(size=8, color=B1, opacity=.75, line=dict(color='white', width=1)), name='On time % (181 days)',
              customdata=dh.order_placement_date.dt.strftime('%d %b'), hovertemplate='%{customdata}: %{x} orders, OT %{y:.1f}%<extra></extra>')
f.add_scatter(x=dh.n, y=dh.OTIF * 100, mode='markers', marker=dict(size=8, color=OR, opacity=.75, symbol='diamond', line=dict(color='white', width=1)), name='OTIF % (181 days)',
              customdata=dh.order_placement_date.dt.strftime('%d %b'), hovertemplate='%{customdata}: %{x} orders, OTIF %{y:.1f}%<extra></extra>')
f.add_scatter(x=xs, y=a + b * xs, mode='lines', line=dict(color=INK, width=2), name=f'OT fit: r = {r:.2f}', hoverinfo='skip')
f.update_xaxes(title='Orders placed that day'); f.update_yaxes(title='% of that day\'s orders', range=[0, 80])
f.update_layout(legend=dict(orientation='h', y=1.02, yanchor='bottom'))
style(f, 'Busier days run later, but OTIF does not move: capacity is not the main cause',
      'OT vs daily orders r = -0.46 (Holm p < 0.001), about -1.2 pp OT per +1 SD of volume; OTIF r = -0.07 (p = 0.38). 29-30 Aug excluded (truncated extract).', 'Q09 (a1).', h=500)
save(f, 'q09_volume_scatter')

# ---------- Q10 dot plot: observed vs expected order IF by lines ----------
t10 = J('a2', 10)['tables']['by_n_lines']
t10 = pd.DataFrame(t10) if isinstance(t10, list) else pd.DataFrame(t10)
print('Q10 table cols:', list(t10.columns)[:12])
SAVE10 = t10
t10 = t10[t10.orders >= 50]
lab = t10.n_lines.astype(str)
f = go.Figure()
t10 = t10.assign(n_lines=t10.n_lines.astype(int)); lab = t10.n_lines.astype(str)
for i, r in t10.iterrows():
    f.add_scatter(x=[r.exp_IF * 100, r.obs_IF * 100], y=[str(int(r.n_lines))] * 2, mode='lines', line=dict(color='#cfcfcf', width=2), showlegend=False, hoverinfo='skip')
f.add_scatter(x=t10.exp_IF * 100, y=lab, mode='markers', marker=dict(size=12, color='white', line=dict(color=INK, width=2)), name='Expected: network line fill ^ lines',
              hovertemplate='%{y} lines: expected %{x:.1f}%<extra></extra>')
f.add_scatter(x=t10.obs_IF * 100, y=lab, mode='markers', marker=dict(size=12, color=OR, line=dict(color='white', width=2)), name='Observed order in-full %',
              customdata=t10.orders, hovertemplate='%{y} lines: observed %{x:.1f}% (n=%{customdata:,})<extra></extra>')
f.update_yaxes(title='Lines per order', type='category', autorange='reversed'); f.update_xaxes(title='Orders delivered in full, %', range=[0, 75])
f.update_layout(legend=dict(orientation='h', y=1.02, yanchor='bottom'))
style(f, 'Each extra line cuts the chance an order arrives in full; that alone explains the drop',
      'Line fill 66.0% becomes order in-full 52.8% because 44% of orders have 2+ lines. Allowing for account differences, expected 52.9% vs 52.8% observed: no extra order-level effect and no culprit SKU. (The simple network benchmark shown sits slightly below observed in multi-line bands because it ignores account mix.)',
      'Q10 (a2). Bands with fewer than 50 orders omitted.', h=440)
save(f, 'q10_expected_vs_observed')

# ---------- Q11 risk matrix ----------
ch = pd.DataFrame(J('a3', 11)['tables']['chains'])
top = ch['rank'] <= 5
f = go.Figure()
for sel, name, c in [(top, 'Priority watchlist (top 5)', CRIT), (~top, 'Other chains', '#9c9c9c')]:
    s = ch[sel]
    f.add_scatter(x=s.gap_pp, y=s.volume_share * 100, mode='markers+text', text=[c if (sel is top or c in ('Rel Fresh', 'Propel Mart', 'Logic Stores', 'Info Stores', 'Sorefoz Mart')) else '' for c in s.chain], hovertext=s.chain, textposition='top center', textfont=dict(size=10, color=INK),
                  marker=dict(size=s.score / 3 + 6, color=c, opacity=.85, line=dict(color='white', width=2)), name=name,
                  customdata=np.c_[s['rank'], s.score, s.otif * 100, s.target * 100, s.trend_pp],
                  hovertemplate='%{hovertext}<br>Rank %{customdata[0]} · score %{customdata[1]:.0f}<br>OTIF %{customdata[2]:.1f}% vs %{customdata[3]:.0f}% target<br>Jul-Aug vs Mar-Jun %{customdata[4]:+.1f} pp<extra></extra>')
f.update_xaxes(title='OTIF gap to chain target, pp (left = worse)'); f.update_yaxes(title='Share of network orders, %')
f.update_layout(legend=dict(orientation='h', y=1.02, yanchor='bottom'))
style(f, 'Lotus Mart and Acclaimed Stores combine the deepest gap with the most volume: call them first',
      'Bubble size = risk score (40% gap, 15% significance, 20% trend, 25% volume). Unlabelled grey cluster at -33 pp: Expert Mart, Chiptec, Viveks. No chain has a significant recent trend, so gap and volume set the order. Proxy only, not churn proof.', 'Q11 (a3).', h=540)
save(f, 'q11_chain_risk')

# ---------- Monthly metric trend (U6 switch) for dashboard ----------
mo = o.groupby('month').agg(OT=('on_time', 'mean'), IF=('in_full', 'mean'), OTIF=('otif', 'mean'), OT_t=('ot_target', 'mean'), IF_t=('if_target', 'mean'), OTIF_t=('otif_target', 'mean')).reset_index()
lm = l.groupby('month').agg(LIFR=('in_full', 'mean'), d=('delivered_qty', 'sum'), q=('order_qty', 'sum')).reset_index(); mo['LIFR'] = lm.LIFR; mo['VOFR'] = lm.d / lm.q
mets = ['OTIF', 'OT', 'IF', 'LIFR', 'VOFR']
f = go.Figure()
for i, m in enumerate(mets):
    f.add_scatter(x=mo.month, y=mo[m] * 100, mode='lines+markers+text', line=dict(color=B1, width=2), marker=dict(size=9, line=dict(color='white', width=2)),
                  text=[f'{v*100:.1f}%' for v in mo[m]], textposition='top center', name=m, visible=i == 0, hovertemplate='%{x|%b %Y}: %{y:.1f}%<extra>' + m + '</extra>')
    if m + '_t' in mo:
        f.add_scatter(x=mo.month, y=mo[m + '_t'] * 100, mode='lines', line=dict(color=INK, dash='dot', width=2), name='Target', visible=i == 0, hoverinfo='skip')
vis = []
for m in mets:
    v = []
    for mm in mets:
        v += [mm == m] + ([mm == m] if mm + '_t' in mo else [])
    vis.append(v)
f.update_layout(updatemenus=[dict(type='buttons', direction='right', x=0, y=1.13, xanchor='left', showactive=True,
    buttons=[dict(label=m, method='update', args=[{'visible': vis[i]}]) for i, m in enumerate(mets)])])
f.update_yaxes(title='%', range=[0, 105]); f.update_xaxes(dtick='M1', tickformat='%b')
style(f, 'Every metric is flat month to month; none closes on its target', 'Switch metric with the buttons. Dotted line = order-weighted target (none set for LIFR/VOFR).', 'Q06; U6.', h=440)
save(f, 'trend_metric_switch')
json.dump({'files': sorted(FIG)}, open(f'{OUT}/chart_index.json', 'w'))
print('charts:', len(FIG))
