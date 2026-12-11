"""Print or execute an archived round-six run with its exact manifest configuration."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def command(args):
    experiment=args.experiment.resolve()
    if args.phase not in ("capacity","architecture","features","extended","combo","confirm","official","replay"):
        raise ValueError(args.phase)
    records=json.loads((experiment/(args.phase+".json")).read_text())
    matches=[r for r in records if (r["dataset"],r["variant"],r["unit"])==(args.dataset,args.variant,args.unit)]
    if len(matches)!=1:
        raise ValueError(f"Expected one matching run. Found {len(matches)}")
    r=matches[0]
    if args.phase=="replay":
        raise ValueError("Lock, validation and completed official tests are preserved in the archive. Select the official phase to retrain.")
    out=args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Output directory already contains files: {out}")
    edge="roman_empire.npz" if args.dataset=="roman-empire" else "arxiv_edges.npz"
    return [sys.executable,"-Bu","-m",r["module"],"--dataset",r["dataset"],"--unit",str(r["unit"]),
            "--seed",str(r["seed"]),"--arm",r["arm"],"--preset",r["preset"],"--root","data",
            "--edges",f"data/{edge}","--device",args.device,"--out",str(out),*r["args"]]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",type=Path,default=Path("."))
    parser.add_argument("--phase",default="official")
    parser.add_argument("--dataset",choices=("roman-empire","ogbn-arxiv"),required=True)
    parser.add_argument("--variant",required=True)
    parser.add_argument("--unit",type=int,required=True)
    parser.add_argument("--device",default="npu:0")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--run",action="store_true",help="Execute. By default only print the command.")
    args=parser.parse_args()
    cmd=command(args)
    print(shlex.join(cmd),flush=True)
    if args.run:
        base=args.experiment.resolve()
        env=dict(os.environ, PYTHONPATH=os.pathsep.join((str(base),str(base/"src"))),
                 OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(cmd,cwd=base,env=env,check=True)
