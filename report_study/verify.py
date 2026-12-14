"""Check key report numbers using the Python standard library and archived CSVs."""
from collections import Counter
from pathlib import Path
from statistics import mean, median
import csv
import math

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def check(condition, message):
    if not condition:
        raise ValueError(message)

def compare(row, metric, baseline):
    a = metric + '_moe_mod_k256'
    b = metric + '_' + baseline
    delta = float(row[a+'_mean']) - float(row[b+'_mean'])
    se = math.hypot(float(row[a+'_std']), float(row[b+'_std'])) / math.sqrt(int(row['seeds']))
    sign = 1 if metric == 'volume_iou' else -1
    outcome = 0 if abs(delta) <= 2*se else 1 if sign*delta > 0 else -1
    check(outcome == int(row[metric+'_vs_'+baseline]), (row['shape'], metric, baseline))
    return outcome, 100 * delta / float(row[b+'_mean'])

counts = read('results/final/win_counts.csv')
for epochs, n in [(100, 13), (300, 11)]:
    name = f'main_{epochs}ep'
    rows = read(f'results/final/{name}.csv')
    check(len(rows) == n == len({r['shape_id'] for r in rows}), name)
    refs = [r for r in counts if r['table'] == name and r['dataset'] == 'all']
    check(len(refs) == 8, name)
    for r in refs:
        metric, base = r['metric'], r['reference']
        wins, changes = zip(*(compare(x, metric, base) for x in rows))
        c = Counter(wins)
        wtl = [c[i] for i in (1,0,-1)]
        check(wtl == [int(r[k]) for k in ('moe_better','tie','moe_worse')], (name,metric,base))
        check(abs(mean(changes) - 100*float(r['mean_relative_difference'])) < 0.002, metric)
        print(epochs, metric, base, wtl, f'{mean(changes):+.1f}%')
        if epochs == 100 and metric == 'test_mae':
            post = [v for x,v in zip(rows,changes) if x['shape_id'] not in ('101636','278455')]
            print(f'  Median {median(changes):+.1f}%, post hoc mean {mean(post):+.1f}%')

times = {r['model']:float(r['query_ms']) for r in read('results/final/timing.csv') if r['device']=='cpu'}
full, top = times['moe_mod_k256'], times['moe_mod_k256 top-32']
ratios = [round(full/times['mlp_matched_k256']), round(top/times['mlp_matched_k256'],1),
          round(top/times['mlp_256'],1)]
check(ratios == [145,22.1,6.7], ratios)
print('CPU time ratios, full/matched, top 32/matched and top 32/wide', ratios)

rows = read('report_study/anchor_check.csv')
shapes = sorted({r['shape'] for r in rows})
keys = {(r['shape'], r['method'], int(r['seed'])):1000*float(r['near_plane']) for r in rows}
check(len(keys)==len(rows)==165 and len(shapes)==11, 'Geometry study dimensions')
methods = ['iid','random','fps','position','refined']
errors = {m:[mean(keys[s,m,k] for k in (42,43,44)) for s in shapes] for m in methods}
plane = [round(mean(errors[m]),2) for m in methods]
improvements = [sum(x<y for x,y in zip(errors['refined'], errors[m])) for m in methods[:4]]
check(plane == [22.55,22.59,18.79,18.11,17.82] and improvements == [11,11,11,7], (plane,improvements))
print('Near-plane MAE x 1000', dict(zip(methods,plane)), 'refinement wins', improvements)

import json
from paired import load_errors, report

data = load_errors()
for (shape,method,seed), values in data.items():
    if method != 'refined':
        continue
    path = ROOT/'report_study'/'refined'/f'{shape}_{seed}.json'
    run = json.loads(path.read_text())
    h, c, r = run['history'], run['config'], run['metrics']
    check(c['seed']==seed and c['experts']==128 and c['epochs']==len(h['epoch'])==100, path)
    check(h['val_mae'].index(min(h['val_mae']))+1 == r['best_epoch'], path)
    check(all(math.isclose(x,r[y]) for x,y in zip(values,('mae','mae_near'))), path)
report()
