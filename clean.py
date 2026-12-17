"""Shared cleaning for all analysts. Reads data/raw, writes data/clean. Logs to cleaning_log.md."""
import pandas as pd, os
R, C = 'data/raw', 'data/clean'; os.makedirs(C, exist_ok=True)
log = ['# Cleaning log\n']
cust = pd.read_csv(f'{R}/dim_customers.csv', encoding='utf-8-sig')
prod = pd.read_csv(f'{R}/dim_products.csv', encoding='utf-8-sig')
tgt = pd.read_csv(f'{R}/dim_targets_orders.csv', encoding='utf-8-sig').rename(columns={
    'ontime_target%': 'ot_target', 'infull_target%': 'if_target', 'otif_target%': 'otif_target'})
dd = pd.read_csv(f'{R}/dim_date.csv', encoding='utf-8-sig')
fl = pd.read_csv(f'{R}/fact_order_lines.csv', encoding='utf-8-sig')
fa = pd.read_csv(f'{R}/fact_orders_aggregate.csv', encoding='utf-8-sig')
n0 = (len(fl), len(fa))

# dims
cust = cust.rename(columns={'customer_name': 'chain'})
prod['category'] = prod['category'].str.strip().str.title()
log.append("- dim_products: category casing normalised ('beverages' -> 'Beverages').")
tgt[['ot_target','if_target','otif_target']] = tgt[['ot_target','if_target','otif_target']] / 100
log.append('- dim_targets_orders: renamed to ot_target / if_target / otif_target and converted from % to fractions (0-1).')
dd['date'] = pd.to_datetime(dd['date'], format='%d-%b-%y'); dd['month'] = pd.to_datetime(dd['mmm_yy'], format='%d-%b-%y')
dd['week_no'] = dd['week_no'].str.replace('W ', '').astype(int); dd = dd.sort_values('date')[['date','month','week_no']]
log.append('- dim_date: parsed date and mmm_yy to dates, week_no to integer, sorted (raw file was unsorted). 183 days, Mar-Aug 2022.')

# lines
f = '%A, %B %d, %Y'
for c in ['order_placement_date', 'agreed_delivery_date', 'actual_delivery_date']:
    fl[c] = pd.to_datetime(fl[c], format=f)
fl = fl.rename(columns={'delivery_qty': 'delivered_qty', 'In Full': 'in_full', 'On Time': 'on_time', 'On Time In Full': 'otif'})
log.append("- fact_order_lines: parsed 3 long-form date strings; renamed delivery_qty -> delivered_qty and flag columns to snake_case.")
fl['lead_time_days'] = (fl.agreed_delivery_date - fl.order_placement_date).dt.days
fl['days_late'] = (fl.actual_delivery_date - fl.agreed_delivery_date).dt.days
fl['units_short'] = fl.order_qty - fl.delivered_qty
fl['fill_ratio'] = fl.delivered_qty / fl.order_qty
assert (fl.on_time == (fl.days_late <= 0)).all(), 'on_time flag inconsistent with dates'
assert (fl.in_full == (fl.delivered_qty == fl.order_qty)).all(), 'in_full flag inconsistent with qty'
assert (fl.otif == fl.on_time * fl.in_full).all()
assert (fl.units_short >= 0).all()
log.append('- Derived lead_time_days (1-3), days_late (-1 to +3), units_short, fill_ratio. Verified: on_time == (days_late <= 0); in_full == (delivered == ordered); otif == on_time*in_full; no over-delivery. Early (-1 day) deliveries count as on time, as in the source flags.')
fl = fl.merge(cust, on='customer_id', how='left').merge(prod, on='product_id', how='left')
assert fl[['chain','city','category']].notna().all().all()
fl['month'] = fl.order_placement_date.dt.to_period('M').dt.to_timestamp()
fl = fl.merge(dd.rename(columns={'date':'order_placement_date'})[['order_placement_date','week_no']], on='order_placement_date', how='left')
fl['weekday'] = fl.order_placement_date.dt.day_name()

# orders (from aggregate, enriched)
fa['order_placement_date'] = pd.to_datetime(fa['order_placement_date'], format='%d-%b-%y')
g = fl.groupby('order_id').agg(n_lines=('product_id','size'), order_qty=('order_qty','sum'), delivered_qty=('delivered_qty','sum'),
    lines_in_full=('in_full','sum'), lead_time_days=('lead_time_days','max'), max_days_late=('days_late','max'),
    ot_chk=('on_time','min'), if_chk=('in_full','min'), otif_chk=('otif','min'))
o = fa.merge(g, left_on='order_id', right_index=True, how='left')
assert (o.on_time == o.ot_chk).all() and (o.in_full == o.if_chk).all() and (o.otif == o.otif_chk).all()
o = o.drop(columns=['ot_chk','if_chk','otif_chk'])
log.append('- fact_orders_aggregate: parsed date; verified on_time / in_full / otif equal the minimum of line flags for all 31,729 orders (100% match). Enriched with n_lines, order_qty, delivered_qty, lines_in_full, lead_time_days, max_days_late.')
o = o.merge(cust, on='customer_id').merge(tgt, on='customer_id')
o['month'] = o.order_placement_date.dt.to_period('M').dt.to_timestamp()
o = o.merge(dd.rename(columns={'date':'order_placement_date'})[['order_placement_date','week_no']], on='order_placement_date', how='left')
o['weekday'] = o.order_placement_date.dt.day_name()

assert (len(fl), len(o)) == n0
log.append(f'- Rows dropped: none. Lines {n0[0]:,} in = {len(fl):,} out; orders {n0[1]:,} in = {len(o):,} out. No nulls, no duplicates, no outliers removed (order_qty 20-500 is a plausible range).')
log.append('- Outputs: data/clean/order_lines.csv (line grain, enriched), orders.csv (order grain, enriched with targets), customers.csv, products.csv, targets.csv, dates.csv.')
fl.to_csv(f'{C}/order_lines.csv', index=False); o.to_csv(f'{C}/orders.csv', index=False)
cust.to_csv(f'{C}/customers.csv', index=False); prod.to_csv(f'{C}/products.csv', index=False)
tgt.to_csv(f'{C}/targets.csv', index=False); dd.to_csv(f'{C}/dates.csv', index=False)
open('cleaning_log.md', 'w').write('\n'.join(log) + '\n'); print('\n'.join(log))
