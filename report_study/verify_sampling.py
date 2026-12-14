"""Check Section 6 against the distributed tables and model files without loading weights."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile
import sys

STUDY = Path(__file__).resolve().parents[1] / 'role5-anchor-sampling/phase5/guide_audit'
sys.path.insert(0, str(STUDY))
from verify_fps_conclusion import KS, METHODS, cells, read_rows, verified_average


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def main():
    geo_file = STUDY / 'geometry/observations.csv'
    fit_file = STUDY / 'neural/final_runs.csv'
    names, gaps = cells(geo_file, ('probe_max',), range(100, 130))
    shapes, fits = cells(fit_file, ('mae',), (42,), trained=True)
    require({s.split('_')[1] for s in names} == set(shapes), 'Shape sets differ')
    coverage = verified_average(STUDY/'geometry/summary.csv', names, gaps, ('probe_max',))
    scores = verified_average(STUDY/'neural/method_means.csv', shapes, fits, ('mae',))
    print('K   smallest gap   lowest MAE   FPS vs random MAE   shapes improved')
    for k, expected in zip(KS, (14.9, 1.1, -3.7, -6.3, -5.4)):
        geometry_winner = min(METHODS, key=lambda m: coverage[k,m,'probe_max'])
        fit_winner = min(METHODS, key=lambda m: scores[k,m,'mae'])
        changes = [100*(fits[s,k,'fps']['mae']/fits[s,k,'random']['mae']-1) for s in shapes]
        wins = sum(c < 0 for c in changes)
        require(round(fmean(changes), 1) == expected, f'Unexpected MAE change at K={k}')
        require(all(gaps[s,k,'fps']['probe_max'] < gaps[s,k,'random']['probe_max']
                    for s in names), f'Coverage claim failed at K={k}')
        require(geometry_winner == ('poisson' if k == 32 else 'fps'), k)
        require(fit_winner == {32:'random',64:'dpp',128:'d2',256:'dpp',512:'d2'}[k], k)
        if k >= 128:
            require(all(min(METHODS, key=lambda m: gaps[s,k,m]['probe_max']) == 'fps'
                        for s in names), f'Unexpected shape-level winner at K={k}')
        if k == 256:
            require(wins == 7, 'K=256 win count changed')
        print(f'{k:<4}{geometry_winner:<15}{fit_winner:<13}{fmean(changes):+6.1f}%{wins:>15}/13')

    ledger = {(r['shape'],r['k'],r['method']):r for r in read_rows(fit_file)}
    index = read_rows(STUDY/'models/index.csv')
    require(Counter(r['training_machine'] for r in index) == {'Apple M4':368,'Apple M5':87},
            'Unexpected device counts')
    for k in KS:
        archive = f'models_K{k}.zip'
        with ZipFile(STUDY/'models'/archive) as z:
            for row in (r for r in index if r['archive'] == archive):
                key = (row['shape_id'],row['k'],row['method'])
                run = ledger.pop(key)
                require(row['k'] == str(k) and float(row['test_mae']) == float(run['mae'])
                        and row['checkpoint_sha256'] == run['checkpoint_sha256'], key)
                for filename, field in [('best.pt','checkpoint'), ('history.json','history'),
                                        ('metrics.json','metrics')]:
                    data = z.read(row['member_prefix'] + '/' + filename)
                    require(sha256(data).hexdigest() == row[field+'_sha256'], (key, filename))
    require(not ledger, 'Missing models')
    print('Verified 455 fits, 13,650 geometry observations and 455 sets of weights, histories and metrics.')


if __name__ == '__main__':
    main()
