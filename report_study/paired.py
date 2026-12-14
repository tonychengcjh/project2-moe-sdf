"""Load trained seed-level error from the original records and the follow-up."""
import csv
from pathlib import Path
from statistics import mean, stdev
import math

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'role5-anchor-sampling' / 'experiment-records'
SHAPES = {'100028':'Three blocks', '101636':'Harmonic sphere', '509312':'Wireframe', '48495':'Star flake'}
SEEDS = (42,43,44)
METHODS = ('random','fps','refined')

def rows(file):
    with file.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def load_errors():
    data = {}
    for row in rows(BASE/'phase1-paired_training.csv'):
        if row['experts'] == '128':
            for m in METHODS[:2]:
                data['100028',m,int(row['seed'])] = (float(row['test_mae_'+m]),float(row['test_mae_near_'+m]))
    for row in rows(BASE/'phase2-individual_runs.csv'):
        if row['mode'] == 'auto':
            data[row['shape'],row['method'],int(row['seed'])] = (float(row['mae']),float(row['mae_near']))
    for row in rows(HERE/'refined'/'fits.csv'):
        data[row['shape'],'refined',int(row['seed'])] = (float(row['mae']),float(row['mae_near']))
    required = {(s,m,t) for s in SHAPES for m in METHODS for t in SEEDS}
    if set(data) != required:
        raise ValueError(f'Unexpected run set. Missing {required-set(data)}')
    return data

def report():
    data = load_errors()
    for i, metric in enumerate(['Test MAE', 'Near MAE']):
        print(metric, 'x 1000. Each row shows random, FPS and refined FPS.')
        for s in SHAPES:
            a,b,c = [[data[s,m,t][i]*1000 for t in SEEDS] for m in METHODS]
            print(SHAPES[s],*(f'{mean(v):.3f} +/- {stdev(v):.3f}' for v in (a,b,c)))
            for control,v in [('random',a),('fps',b)]:
                delta = mean(c)-mean(v)
                cutoff = 2*math.hypot(stdev(v), stdev(c))/math.sqrt(3)
                status = 'tie' if abs(delta)<=cutoff else ('better' if delta<0 else 'worse')
                print(f'  vs {control} {100*delta/mean(v):+.1f}%, lower in {sum(x<y for x,y in zip(c,v))}/3 seeds, 2SE {status}')

if __name__ == '__main__':
    report()
