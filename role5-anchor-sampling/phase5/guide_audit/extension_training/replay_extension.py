"""Independently load and evaluate 195 published checkpoints on the current Apple MPS device."""
import argparse
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

import train_extension as training


def open_run(args, stage):
    source=training.read(args.training_protocol)
    checks=training.read(args.training_checks)
    training.require(checks["protocol_sha256"]==training.digest(args.training_protocol),"Training protocol checksum mismatch")
    training.require(checks["runner_sha256"]==training.digest(Path(training.__file__)),"Version of training source differs")
    training.require(checks["cells"]==195 and checks["seed"]==42 and checks["epochs"]==100
                     and set(checks["methods"])==set(training.METHODS) and tuple(checks["budgets"])==training.BUDGETS,
                     "Invalid recorded training scope")
    all_fit_dirs={p.name for p in args.fit_root.iterdir() if p.is_dir()}
    suite=training.Sweep(SimpleNamespace(repo=args.repo,processed=args.processed,out=stage,fit_root=args.fit_root,
                                         sampler_sha256=source["sampler_sha256"]))
    training.require(all_fit_dirs=={training.cell_name(c) for c in suite.cells},"195 archived training directories required")
    detected=training.read(stage/"protocol.json")
    # The comparable protocol and original data versions remain unchanged when
    # the validation machine uses another Apple chip, host OS, or torch build.
    for label,value in source.items():
        if label!="environment":
            training.require(label in detected and value==detected[label],f"Protocol differs: {label}")
    training_info=source["environment"]
    training.require(training_info.get("backend")=="mps" and training_info.get("architecture")=="arm64" and
                     bool(training_info.get("chip")) and checks["training_device"]==training_info["chip"] and
                     checks["backend"]==training_info["backend"],"Invalid training machine record")
    current_machine=suite.machine.copy()
    # check_fit verifies each metrics.json's original training identity.
    # The actual forward pass still runs with the CURRENT process's PyTorch/MPS.
    suite.machine=training_info
    return suite,current_machine,checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",required=True,type=Path)
    parser.add_argument("--processed",required=True,type=Path)
    parser.add_argument("--fit-root",required=True,type=Path,help="A directory containing only the 195 extracted fit directories")
    parser.add_argument("--training-protocol",required=True,type=Path,help="Published training protocol.json")
    parser.add_argument("--training-checks",required=True,type=Path,help="Published training checks.json")
    parser.add_argument("--out",required=True,type=Path,help="Independent replay output directory")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.out.resolve() in (args.training_protocol.resolve().parent,args.training_checks.resolve().parent,args.fit_root.resolve()):
        parser.error("--out must differ from original training or unpacked fit directories")
    with TemporaryDirectory() as tmp:
        suite,current,source_checks=open_run(args,Path(tmp))
        rows=[]
        for cell in suite.cells:
            data,cfg,ids,identity=suite.setup(cell,reselect=True)
            folder=suite.fits/training.cell_name(cell)
            row=suite.check_fit(cell,data,cfg,ids,identity,folder)
            row.update(evaluation_device=current["chip"],evaluation_backend=current["backend"],
                       evaluation_torch=str(torch.__version__),evaluation_os=platform.platform())
            rows.append(row)
        table=args.out/"verified_runs.csv"
        training.write_csv(table,rows)
        record=dict(verified_cells=len(rows),training_device_info=suite.machine,evaluation_device_info=current,
                    original_training_checks_sha256=training.digest(args.training_checks),
                    training_protocol_sha256=training.digest(args.training_protocol),
                    training_runner_sha256=source_checks["runner_sha256"],sampler_sha256=suite.sampler_sha,
                    replay_script_sha256=training.digest(Path(__file__)),table_sha256=training.digest(table),
                    max_test_difference=max(r["max_test_delta"] for r in rows),
                    max_validation_difference=max(r["validation_delta"] for r in rows),
                    test_metrics=["mae","mse","mae_uniform","mae_near_small_sigma","mae_near_large_sigma","mae_near"],
                    validation_metrics=["mae"],absolute_tolerance=training.TOL,verified_at=training.now())
        training.write_json(args.out/"checks.json",record)
        print(f"Verified {record['verified_cells']} published models from {suite.machine['chip']} on {current['chip']}. "
              f"Maximum test/validation differences {record['max_test_difference']:.3g}/{record['max_validation_difference']:.3g}")


if __name__=="__main__":
    main()
