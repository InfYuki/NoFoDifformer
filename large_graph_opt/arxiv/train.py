"""Official chronological ogbn-arxiv experiment. Run with the NoFo source on PYTHONPATH."""
import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

from models.nofo_experimental import optimizer_groups
from nofo_device import resolve_device
from scripts.official_data import load_official_data
from scripts.train import build_training_model
from utils import seed_everything


def prepare(root):
    with gzip.open(root / "edge.csv.gz", "rt") as stream:
        edges = np.loadtxt(stream, dtype=np.int32, delimiter=",")
    np.savez(root / "edges.npz", edges=edges)


def adjacency(path, n):
    with np.load(path) as f:
        src, dst = f["edges"].T
    adj = sp.csr_matrix((np.ones(len(src), dtype=np.bool_), (src, dst)), shape=(n,n))
    adj = adj.maximum(adj.T)
    adj.setdiag(False)
    adj.eliminate_zeros()
    return adj


def symmetric_propagation(adj, device):
    coo = adj.tocoo()
    invsqrt = np.maximum(1, np.diff(adj.indptr)).astype(np.float64) ** -.5
    w = torch.from_numpy((invsqrt[coo.row] * invsqrt[coo.col]).astype(np.float32)).to(device)[:, None]
    row = torch.from_numpy(coo.row.astype(np.int64)).to(device)
    col = torch.from_numpy(coo.col.astype(np.int64)).to(device)
    # The edge weights are fixed and symmetric. This backward avoids storing
    # edge-sized intermediate activations between layers.
    def apply_adjacency(x):
        return torch.zeros_like(x).index_add_(0, row, x[col] * w)

    class SymmetricAggregation(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return apply_adjacency(x)

        @staticmethod
        def backward(ctx, grad):
            return apply_adjacency(grad.contiguous())
    return SymmetricAggregation.apply


def build(flags, e, u, x, y, device):
    cfg = SimpleNamespace(architecture="band_residual", optimization="original",
                          nlayer=flags.depth, hidden_dim=flags.width, dim=16, nheads=2, k=3,
                          num_layers=1, num_freq=8, Omega=50., delta_min=.25, weight_penalty=1e-4,
                          tran_dropout=flags.dropout, feat_dropout=flags.feature_dropout, prop_dropout=0.,
                          norm="none" if flags.mode=="trunc_class" else "layer")
    model = build_training_model(cfg, int(y.max()) + 1, x.size(1), device)
    if flags.mode not in {"trunc_class","trunc_hidden"}:
        from large_graph_opt.model.local_graph import install_local_path, topology_features
        adj = adjacency(flags.data / "edges.npz", len(x))
        structural = topology_features(adj) if flags.mode in {"both","structure","structure_gated"} else None
        install_local_path(model, symmetric_propagation(adj, device), mode=flags.mode, structure=structural)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--tag", default="run")
    p.add_argument("--device",default="cpu")
    p.add_argument("--mode", choices=("trunc_class","trunc_hidden","baseline","local","structure","both","structure_gated"),default="baseline")
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--depth",type=int,default=3)
    p.add_argument("--dropout",type=float,default=.4)
    p.add_argument("--feature-dropout",type=float,default=.3)
    p.add_argument("--lr",type=float,default=.005)
    p.add_argument("--decay",type=float,default=5e-4)
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--patience",type=int,default=80)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--standardize", action="store_true",
                   help="Center and scale raw node features with training-node statistics")
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--replay",type=Path)
    p.add_argument("--metric",choices=("valid","test"),default="valid")
    a = p.parse_args()
    if a.prepare:
        return prepare(a.data)
    if a.metric=="test" and not a.replay:
        p.error("test requires a frozen checkpoint")
    device = resolve_device(a.device)
    if a.replay:
        ckpt = torch.load(a.replay, map_location="cpu", weights_only=True)
        for key in ("mode","width","depth","dropout","feature_dropout","lr","decay","seed"):
            setattr(a,key,ckpt["config"][key])
        a.standardize=ckpt["config"].get("standardize", False)
    seed_everything(a.seed,device)
    (e,u,x,y),parts=load_official_data("ogbn-arxiv",a.data / "nofo_cache",0)
    if a.standardize:
        train_x=x[parts[0]]
        x=(x-train_x.mean(0))/train_x.std(0).clamp_min(1e-6)
    net=build(a,e,u,x,y,device)
    e,u,x,y=(t.to(device) for t in (e,u,x,y))
    tr,va=(torch.as_tensor(t,device=device) for t in parts[:2])
    if a.replay:
        net.load_state_dict(ckpt["state"])
        net.eval()
        idx=va if a.metric=="valid" else torch.as_tensor(parts[2],device=device)
        with torch.no_grad():
            hit=(net(e,u,x)[idx].argmax(1)==y[idx]).sum().item()
        print(json.dumps(dict(metric=a.metric,hits=hit,count=idx.numel(),accuracy=hit/idx.numel(),epoch=ckpt["epoch"])))
        return
    dest=a.out/a.tag
    dest.mkdir(parents=True,exist_ok=False)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    (dest/"config.json").write_text(json.dumps(config,indent=2))
    opt=torch.optim.Adam(optimizer_groups(net,a.decay,no_decay_freq=False),lr=a.lr,weight_decay=a.decay)
    best=-1
    minloss=math.inf
    stale=0
    start=time.monotonic()
    with (dest/"epochs.csv").open("w",newline="") as output:
        writer=csv.writer(output)
        writer.writerow(["epoch","loss","val_loss","val_acc","elapsed"])
        for ep in range(1,a.epochs+1):
            net.train()
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(e,u,x)[tr],y[tr])
            loss.backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                val_logits=net(e,u,x)[va]
                vl=F.cross_entropy(val_logits,y[va]).item()
                acc=(val_logits.argmax(1)==y[va]).float().mean().item()
            if not math.isfinite(vl):
                raise ValueError(f"non-finite validation loss at {ep}")
            if acc>best:
                best,epoch=acc,ep
                tmp=dest/"best.tmp"
                torch.save(dict(config=config,state=net.state_dict(),epoch=ep,validation=acc),tmp)
                os.replace(tmp,dest/"best.pt")
            writer.writerow((ep,loss.item(),vl,acc,time.monotonic()-start))
            output.flush()
            if vl<minloss:
                minloss,stale=vl,0
            else:
                stale+=1
            if stale>=a.patience:
                break
    result=dict(epochs=ep,epoch_best=epoch,validation=best,elapsed=time.monotonic()-start,
                parameters=sum(t.numel() for t in net.parameters() if t.requires_grad))
    (dest/"result.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=="__main__":
    main()
