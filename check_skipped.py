import csv
import os

for stratum in ['XL_le5B', 'HH_le5B', 'PTV_le5B', 'XL_gt5B']:
    path = os.path.expanduser(f'~/Downloads/scraper_v10/sampled_{stratum}.csv')
    if not os.path.exists(path):
        print(f'{stratum}: not found')
        continue
    
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    
    no_url = sum(1 for r in rows if not r.get('detailUrl', '').strip())
    
    keys = []
    for r in rows:
        nn = r.get('notifyNo', '')
        nv = r.get('notifyVersion', '00')
        keys.append(f'{nn}_{nv}')
    
    dupes = len(keys) - len(set(keys))
    empty_key = sum(1 for k in keys if k.startswith('_') or k == '_00')
    
    print(f'{stratum}: {len(rows)} sampled, {no_url} empty URL, {dupes} duplicate keys, {empty_key} empty notifyNo')
