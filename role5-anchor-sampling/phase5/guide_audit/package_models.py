"""Standardize all seven samplers in five deterministic, independently checked model archives."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

BUDGETS=(32,64,128,256,512)
METHODS=("random","fps","d2","poisson","kmedoids","curvature","dpp")
FILES=("best.pt","history.json","metrics.json")
CHECKSUM_KEYS=("checkpoint_sha256","history_sha256","metrics_sha256")
TEST_KEYS={"mae","mse","mae_near","mae_uniform","mae_near_small_sigma","mae_near_large_sigma"}
HISTORY_KEYS={"epoch","train_loss","val_mae","val_mse","seconds","best_epoch","best_val_mae"}
SCHEMA="role5.model-metrics.v1"


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sha(content):
    return hashlib.sha256(content).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def encoded(obj):
    return (json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def keyed(rows):
    result={(r["shape"],int(r["k"]),r["method"]):r for r in rows}
    require(len(result)==len(rows),"Duplicate shape/K/method")
    return result


def archived_files(archives,entry):
    return tuple(archives[entry["archive"]].read(entry["member_prefix"]+"/"+name) for name in FILES)


def zip_add(z,name,data):
    entry=ZipInfo(name,date_time=(1980,1,1,0,0,0))
    entry.compress_type=ZIP_DEFLATED
    entry.create_system=3
    entry.external_attr=0o100644<<16
    z.writestr(entry,data,compresslevel=3)


def uniform_record(entry,row,original):
    cfg=original["config"]
    ids=original.get("anchor_indices")
    ids_sha=sha(b"".join(int(i).to_bytes(8,"little",signed=True) for i in ids)) if ids is not None else None
    if "anchor_sha256" in original:
        require(original["anchor_sha256"]==ids_sha,"Recorded anchor digest mismatch")
    inputs=original.get("input_sha256",original.get("sample_sha256",original.get("input_hashes")))
    require(isinstance(inputs,dict) and bool(inputs),"Missing input digests")
    test=original["test"]
    require(set(test)==TEST_KEYS and all(math.isfinite(v) and v>=0 for v in test.values()),"Invalid test metrics")
    require(str(original["shape_id"])==row["shape"] and cfg["experts"]==int(row["k"]) and
            cfg["anchor_sampling"]==row["method"] and cfg["epochs"]==int(row["epochs"])==100 and
            cfg["seed"]==int(row["seed"])==42 and cfg["device"]==row["training_backend"],"Config differs from ledger")
    for key,actual in (("mae","mae"),("mse","mse"),("near_mae","mae_near"),("uniform_mae","mae_uniform")):
        require(abs(float(row[key])-test[actual])<=1e-6,"Test metric differs from verified ledger")
    require(original["best_epoch"]==int(entry["best_epoch"]) and entry["checkpoint_sha256"]==row["checkpoint_sha256"],
            "Index differs from ledger")
    if original.get("checkpoint_sha256") is not None:
        require(original["checkpoint_sha256"]==entry["checkpoint_sha256"],"Recorded checkpoint digest mismatch")
    if original.get("history_sha256") is not None:
        require(original["history_sha256"]==entry["history_sha256"],"Recorded history digest mismatch")
    return dict(schema_version=SCHEMA,shape_id=row["shape"],shape_name=row["shape_name"],k=int(row["k"]),
                method=row["method"],seed=int(row["seed"]),epochs=int(row["epochs"]),config=cfg,
                dataset_version=original["dataset_version"],input_sha256=inputs,
                best_epoch=original["best_epoch"],val_mae=original["val_mae"],test=test,
                train_seconds=original["train_seconds"],sigma_init=original["sigma_init"],
                anchor_indices=ids,anchor_sha256=ids_sha,checkpoint_sha256=entry["checkpoint_sha256"],
                history_sha256=entry["history_sha256"],
                provenance=dict(source=row["source"],assignment=row["assignment"],training_machine=row["training_machine"],
                                training_backend=row["training_backend"],evaluation_machine=row["evaluation_machine"],
                                torch_version=original["torch_version"],source_commit=original.get("source_commit"),
                                source_sha256=original.get("source_sha256",original.get("source_hashes")),
                                sampler_sha256=original.get("sampler_sha256"),runner_sha256=original.get("runner_sha256"),
                                archive=entry["archive"],member_prefix=entry["member_prefix"],
                                original_metrics_sha256=entry["metrics_sha256"]))


def build(audit,target):
    index_path=audit/"model_index.csv"
    ledger_path=audit/"neural/final_runs.csv"
    old_index=keyed(read_csv(index_path))
    ledger=keyed(read_csv(ledger_path))
    receipt=json.loads((audit/"release_checks.json").read_text())
    require(file_sha(index_path)==receipt["index_sha256"] and file_sha(ledger_path)==receipt["ledger_sha256"],
            "Input index or ledger fingerprint differs from release")
    shapes=sorted({s for s,_,_ in ledger})
    require(len(shapes)==13 and set(ledger)==set(old_index)==set(itertools.product(shapes,BUDGETS,METHODS)),
            "Incomplete shape × K × method grid")
    packs={r["archive"] for r in old_index.values()}
    require(len(packs)==10,"Expected ten source archives")
    rows=[]
    schema_keys=None
    origin_schemas=set()
    original_digests={}
    with ExitStack() as stack:
        archives={}
        for name in sorted(packs):
            path=audit/name
            ident="extension" if name.startswith("extension_training/") else "original"
            expected_sha=receipt["models_sha256"][ident][path.name]
            require(file_sha(path)==expected_sha,f"Input ZIP hash mismatch: {name}")
            original_digests[name]=expected_sha
            archives[name]=stack.enter_context(ZipFile(path))
        for k in BUDGETS:
            label=f"models_K{k}.zip"
            with ZipFile(target/label,"w") as new:
                for method,shape in itertools.product(METHODS,shapes):
                    key=shape,k,method
                    entry,row=old_index[key],ledger[key]
                    prefix=f"{method}/{shape}"
                    data=archived_files(archives,entry)
                    require(all(sha(raw)==entry[field] for raw,field in zip(data,CHECKSUM_KEYS)),f"Source payload mismatch: {key}")
                    hist=json.loads(data[1])
                    original=json.loads(data[2])
                    origin_schemas.add(tuple(sorted(original)))
                    require(set(hist)==HISTORY_KEYS and hist["epoch"]==list(range(1,101)) and
                            all(len(hist[n])==100 and all(map(math.isfinite,hist[n])) for n in ("train_loss","val_mae","val_mse","seconds")),
                            f"Invalid history: {key}")
                    require(hist["val_mae"].index(min(hist["val_mae"]))+1==hist["best_epoch"]==original["best_epoch"] and
                            hist["best_val_mae"]==min(hist["val_mae"])==original["val_mae"],f"Best epoch differs: {key}")
                    record=uniform_record(entry,row,original)
                    fields=(tuple(sorted(record)),tuple(sorted(record["provenance"])),
                            tuple(sorted(record["config"])),tuple(sorted(record["test"])))
                    if schema_keys is None:
                        schema_keys=fields
                    require(schema_keys==fields,"Output schema differs")
                    metrics=encoded(record)
                    for file,contents in zip(FILES,(data[0],data[1],metrics)):
                        zip_add(new,prefix+"/"+file,contents)
                    rows.append(dict(shape_id=shape,shape_name=row["shape_name"],k=k,method=method,
                                     seed=42,epochs=100,source=row["source"],assignment=row["assignment"],
                                     training_machine=row["training_machine"],training_backend=row["training_backend"],
                                     evaluation_machine=row["evaluation_machine"],best_epoch=record["best_epoch"],
                                     val_mae=record["val_mae"],test_mae=original["test"]["mae"],test_mse=original["test"]["mse"],
                                     test_near_mae=original["test"]["mae_near"],test_uniform_mae=original["test"]["mae_uniform"],
                                     archive=label,member_prefix=prefix,checkpoint_sha256=entry["checkpoint_sha256"],
                                     history_sha256=entry["history_sha256"],metrics_sha256=sha(metrics),
                                     source_archive=entry["archive"],source_member_prefix=entry["member_prefix"],
                                     source_metrics_sha256=entry["metrics_sha256"]))
            # Re-open the actual output bytes and compare against the source of *each* model.
            selected=[r for r in rows if r["k"]==k]
            with ZipFile(target/label) as packed:
                names=packed.namelist()
                expected={r["member_prefix"]+"/"+f for r in selected for f in FILES}
                require(len(selected)==91 and set(names)==expected and len(names)==273 and packed.testzip() is None,
                        "Incomplete or duplicate output ZIP entries")
                for r in selected:
                    key=r["shape_id"],k,r["method"]
                    old=archived_files(archives,old_index[key])
                    exported=[packed.read(r["member_prefix"]+"/"+n) for n in FILES]
                    require(exported[:2]==list(old[:2]),"Output weights or history differed")
                    original=json.loads(old[2])
                    u=json.loads(exported[2])
                    require(u==uniform_record(old_index[key],ledger[key],original) and
                            u["test"]==original["test"] and u["config"]==original["config"] and
                            u["val_mae"]==original["val_mae"] and sha(exported[2])==r["metrics_sha256"],
                            "Output metrics validation failed")
    write_csv(target/"index.csv",rows)
    chips=dict(Counter(r["training_machine"] for r in rows))
    require(chips=={"Apple M4":368,"Apple M5":87},"Unexpected source counts")
    checks=dict(schema_version=SCHEMA,models=len(rows),shapes=len(shapes),samplers=len(METHODS),methods=METHODS,
                budgets=BUDGETS,by_budget={str(k):91 for k in BUDGETS},by_training_machine=chips,epochs_per_model=100,
                total_recorded_epochs=45500,seed=42,models_excluding_calibration_and_smoke=True,
                input_metrics_layouts=len(origin_schemas),output_metrics_layouts=1,
                byte_identical_best_weights=455,byte_identical_histories=455,exact_original_test_dictionaries=455,
                source_ledger_sha256=file_sha(ledger_path),source_index_sha256=file_sha(index_path),
                source_archives_sha256=original_digests,files_sha256={
                    path.name:file_sha(path) for path in sorted(target.glob("models_K*.zip"))+[target/"index.csv"]})
    (target/"checks.json").write_bytes(encoded(checks))
    links=" · ".join(f"[K={k}](models_K{k}.zip)" for k in BUDGETS)
    (target/"README.md").write_text(f"""# 455 个已训练模型的统一下载

13 个形状 × 7 种采样方法 × 5 档 K，每个配置 100 轮、种子 42。每个 ZIP 包含 91 个模型。Apple M4 训练 368 个，Apple M5 训练 87 个，两个训练来源合并在同一目录结构中。训练设备与复评设备分别记载。

{links}

用 [index.csv](index.csv) 按形状 ID、报告名、方法、K 或训练设备查找记录。解压后依次进入 `方法/形状ID/`，例如 `fps/100028/`。每个目录有三个文件。

| 文件 | 内容 |
|---|---|
| `best.pt` | 最低验证 MAE 对应的原始 PyTorch 检查点。|
| `history.json` | 原始逐轮历史，记录 100 轮的训练损失、验证误差、累计耗时和最佳轮次。|
| `metrics.json` | 统一格式 `{SCHEMA}`，包含配置、六项测试指标、最佳验证 MAE、锚点及来源。|

历史实验未记录的溯源字段用 JSON `null` 表示。每份指标中的 `provenance.archive` 与 `member_prefix` 指向十个原始归档中的具体模型，原始归档路径相对于上一级 `guide_audit/`。相同路径下的 `provenance.original_metrics_sha256` 可用于核对原记录。统一包保持所有权重和逐轮历史的字节完全相同，六项测试指标与原记录逐值一致。

[完整性校验及 SHA-256](checks.json) · [原始十包索引](../model_index.csv) · [455 项精度总表](../neural/final_runs.csv)

从 `guide_audit` 目录执行 `python3 package_models.py`，会从原始索引、总表和十个证据包重新生成五个统一包并逐项回读核对。
""",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    audit=args.audit.resolve()
    out=audit/"models"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".standardize-",dir=audit) as tmp:
        stage=Path(tmp)
        build(audit,stage)
        # Publish checksum receipt last. Existing files survive any failure during validation.
        for file in sorted(stage.iterdir(),key=lambda p:(p.name=="checks.json",p.name)):
            os.replace(file,out/file.name)
    print("Verified 455 models in five archives, 91 models per budget.")


if __name__=="__main__":
    main()
