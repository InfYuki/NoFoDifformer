"""Export the validation runs from train_full_band without accessing test labels."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def export(root):
    columns = ["dataset","experiment","split","seed","validation_pct","best_epoch","epochs","budget",
               "patience","width","depth","feature_dropout","attention_dropout","lr","plateau",
               "structure","standardize","hops","completion","independent","parameters","seconds"]
    summary=[]
    with (root/"validation_runs.csv").open("w",newline="") as f:
        table=csv.DictWriter(f,columns)
        table.writeheader()
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            group=[]
            for pattern in ("roman-empire-s*.json","ogbn-arxiv-s*.json"):
                for path in sorted(folder.glob(pattern)):
                    j=json.loads(path.read_text())
                    cfg=j["model"]
                    item=dict(dataset=j["dataset"],experiment=folder.name,split=j["split"],seed=j["seed"],
                              validation_pct=100*j["valid"],best_epoch=j["best_epoch"],epochs=j["epochs"],
                              budget=j["budget"],patience=j["patience"],width=cfg["hidden_dim"],depth=cfg["nlayer"],
                              feature_dropout=cfg["feat_dropout"],attention_dropout=cfg["tran_dropout"],lr=j["lr"],
                              plateau=j.get("plateau",0),structure=j["structural"],standardize=j.get("standardize",False),
                              hops=j.get("hops",0),completion=j.get("completion",0),independent=j.get("independent",False),
                              parameters=j["parameters"],seconds=j["seconds"])
                    table.writerow(item)
                    group.append(item)
            if group:
                values=[i["validation_pct"] for i in group]
                confirm=[i["validation_pct"] for i in group if i["dataset"]=="roman-empire" and i["split"]>=3]
                summary.append(dict(dataset=group[0]["dataset"],experiment=folder.name,n=len(values),
                                    validation_mean=mean(values),validation_std=stdev(values) if len(values)>1 else None,
                                    first_three_mean=mean(values[:3]),remaining_splits_mean=mean(confirm) if confirm else None))
    (root/"validation_groups.json").write_text(json.dumps(summary,indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    export(p.parse_args().root)
