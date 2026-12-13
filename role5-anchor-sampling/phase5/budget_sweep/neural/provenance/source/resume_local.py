"""Resume the original local assignment, then train the missing returned cells on MPS."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def key(row):
    return (row["shape"], int(row["k"]), row["method"], int(row["seed"]), int(row["epochs"]))


def checked_write(path, content):
    if path.is_file():
        if path.read_bytes() != content:
            raise ValueError(f"Input changes an existing immutable assignment: {path}")
    else:
        path.write_bytes(content)


def main():
    root=Path.cwd()
    hand=root/"分布式训练交接"
    local=root/"第五阶段_多方法对照/budget_sweep/neural"
    takeover=hand/"本机接管"
    takeover.mkdir(exist_ok=True)
    with (takeover/".resume.lock").open("a") as guard:
        fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        friend=hand/"朋友回传_放这里/角色5_交接包"
        friend_tasks={key(row) for row in records(hand/"assigned_friend.csv")}
        local_tasks={key(row) for row in records(hand/"assigned_local.csv")}
        earlier={key(row) for row in records(hand/"已完成快照.csv")}
        claimed=friend/"剩余任务_7个.csv"
        missing={key(row) for row in records(claimed)}
        complete=set()
        for cell in friend_tasks:
            shape,k,method,seed,epochs=cell
            folder=friend/"role5_friend/results/fits"/f"{shape}_K{k}_s{seed}_{method}"
            if all((folder/file).is_file() for file in ("metrics.json","history.json","best.pt")):
                complete.add(cell)
        assert len(friend_tasks)==len(local_tasks)==94 and len(earlier)==72
        assert len(friend_tasks | local_tasks | earlier)==260
        assert friend_tasks-complete==missing and len(missing)==7
        assignment=takeover/"assigned_takeover.csv"
        checked_write(assignment,claimed.read_bytes())
        for out,part in ((local,hand/"assigned_local.csv"),(takeover,assignment)):
            command=[sys.executable,"-u",str(local/"run.py"),"--repo",str(root/"project2-moe-sdf"),
                     "--processed",str(root.parent/"data/processed"),"--out",str(out),
                     "--phase1_fits",str(root/"锚点采样对照实验/运行记录/训练"),"--assignment",str(part)]
            with (out/"training.log").open("a",buffering=1) as log:
                print("RESUME",datetime.now().astimezone().isoformat(),part.name,file=log,flush=True)
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,
                               env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1"})
        local_done={key(row) for row in records(local/"runs.csv")}
        takeover_done={key(row) for row in records(takeover/"runs.csv") if row["source"]=="budget_sweep"}
        assert local_done==local_tasks|earlier and takeover_done==missing and not local_done&takeover_done
        assert len(local_done|takeover_done)==173
        receipt={"original_local_and_historical":len(local_done),"local_takeover":len(takeover_done),
                 "unique_local":len(local_done|takeover_done),"updated_at":datetime.now().astimezone().isoformat(),
                 "runs_csv_sha256":{str(d.relative_to(root)):hashlib.sha256((d/"runs.csv").read_bytes()).hexdigest()
                                    for d in (local,takeover)}}
        tmp=takeover/"local_completion.tmp"
        tmp.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        tmp.replace(takeover/"local_completion.json")
        print(json.dumps(receipt,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
