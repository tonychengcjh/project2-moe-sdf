"""Evaluate archived parameter-matched MLPs and both local MoEs on the same CPU and split."""
import hashlib
import json
import statistics
import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parents[1]
PROJECT = BASE.parent
sys.path.insert(0, str(PROJECT))
from src.models import build_model, count_parameters, matched_mlp_config
from src.train import dataset_path_for_shape, evaluate, load_dataset


def run():
    torch.set_num_threads(3)
    data, metadata, version = load_dataset(PROJECT, dataset_path_for_shape(PROJECT, '100028'))
    for field in ('x_test', 'sdf_test', 'region_test'):
        assert hashlib.sha256(data[field].tobytes()).hexdigest() == metadata['array_sha256'][field]
    handoff = PROJECT / 'moe-sdf-local'
    archive = {}
    for path in (handoff / 'results/runs').glob('*_mlp_100028/config.json'):
        record = json.loads(path.read_text())
        cfg = record['config']
        if record['git_commit']=='fe86bbc' and record['data_version']==version and cfg['epochs']==100:
            key = (cfg['hidden_dim'], cfg['seed'])
            if key in archive: raise ValueError(f'Ambiguous MLP reference: {key}')
            archive[key] = (record, handoff/'checkpoints'/record['run_id']/'best.pt')
    rows = []
    summary = {}
    for k in (64,128,256):
        by_method = {'mlp': [], 'random': [], 'fps': []}
        for seed in (42,43,44):
            for method in ('random','fps','mlp'):
                if method != 'mlp':
                    folder = BASE/'运行记录'/'训练'/f'100028_K{k}_s{seed}_{method}'
                    rec = json.loads((folder/'metrics.json').read_text())
                    assert rec['dataset_version'] == version
                    source = folder/'best.pt'
                    run_id = folder.name
                    width = matched_mlp_config(rec['parameters'])['hidden_dim']
                    train_commit, train_device = rec['source_commit'], rec['machine']
                else:
                    rec, source = archive[width,seed]
                    run_id = rec['run_id']
                    train_commit, train_device = rec['git_commit'], rec['device']
                with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                    ck = torch.load(source, map_location='cpu', weights_only=True)
                cfg = rec['config']
                assert cfg['epochs']==100 and cfg['seed']==seed and cfg['batch_size']==512
                model = build_model(cfg, data)
                model.load_state_dict(ck['model_state'])
                metrics = evaluate(model, data['x_test'], data['sdf_test'], 'cpu', data['region_test'])
                by_method[method].append(metrics['mae'])
                rows.append(dict(experts_reference=k, seed=seed, method=method, run_id=run_id,
                                 trained_on=train_device, training_commit=train_commit, parameters=count_parameters(model),
                                 test_mae=metrics['mae'], test_mse=metrics['mse'], best_epoch=ck['epoch']))
        summary[k] = {key:statistics.mean(vals) for key,vals in by_method.items()}
    output = BASE/'结果/数据/mlp_reference.json'
    output.write_text(json.dumps(dict(shape='100028', data_version=version, test_queries=len(data['x_test']),
                                      evaluation_device='cpu', means=summary, runs=rows), indent=2)+'\n')
    print(summary)
    for k in summary:
        vals=summary[k]
        print(k, 'random improvement %',round(100*(1-vals['random']/vals['mlp']),1),
              'fps improvement %',round(100*(1-vals['fps']/vals['mlp']),1),
              [(row['method'],row['parameters']) for row in rows if row['experts_reference']==k and row['seed']==42])


if __name__ == '__main__':
    run()
