import argparse, hashlib, importlib.util, json, random, shlex, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

root = Path.cwd()
work = root / "runs/grokformer_reproduction"
sys.path.insert(0, str(root))
from utils import get_split, init_params, seed_everything
from models.model_DTGFKAN import GrokFormer_KAN

spec = importlib.util.spec_from_file_location("official_grok_model", work / "upstream/model.py")
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
datasets = ("cora", "citeseer", "pubmed", "photo", "actor", "texas")
base = dict(epoch=2000, patience=200, norm="none", lr=.01, weight_decay=.0005,
            hidden_dim=128, dim=16, nheads=1, nlayer=1, k=2,
            tran_dropout=.4, feat_dropout=.4, prop_dropout=.4)
grok_keys = {"hidden_dim","dim","nheads","nlayer","k","tran_dropout","feat_dropout","prop_dropout","norm"}
spectral = dict(num_layers=1,num_freq=16,Omega=50.,delta_min=.25,weight_penalty=.0001)
space = {
 "cora": ((1,2),(1,2),(1,2,3),(16,32),(.7,.8),(.5,.6),(.6,.7)),
 "citeseer": ((1,2),(1,2,3),(1,2,3),(16,),(.5,.6),(.5,.6,.7),(.3,.5,.6)),
 "pubmed": ((1,2,3),(2,3),(1,2),(16,32),(.3,.4),(.2,.3,.4),(0.,)),
 "photo": ((1,),(2,3),(1,2),(16,),(.4,),(.3,.4),(.1,.2,.3,.4)),
 "actor": ((1,2),(2,),(2,3),(16,32),(0.,.1,.2),(.3,.4,.5),(.4,.5,.6,.7)),
 "texas": ((1,2),(1,2),(1,2,3,4),(16,32),(.5,.6,.7,.8),(.6,.7,.8),(.7,.8)),
}
keys = ("nlayer","k","nheads","dim","tran_dropout","feat_dropout","prop_dropout")

def commands(path, entry, dataset):
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.startswith("python ") or entry not in line: continue
        tokens = shlex.split(line)
        opts = {tokens[i][2:]:tokens[i+1] for i in range(len(tokens)-1) if tokens[i].startswith("--")}
        if opts.get("dataset") == dataset:
            yield {k:type((base|spectral)[k])(v) for k,v in opts.items() if k in base|spectral and k not in {"epoch","patience"}}

def configs(ds, method, paper):
    pool = [paper.copy()]
    if method=="nofo":
        pool[0].update(spectral)
    entry = "scripts.train_org" if method=="grok" else "scripts.train "
    for x in commands(root/"scripts/run.sh", entry, ds):
        cfg = base | (spectral if method=="nofo" else {}) | x
        if method=="grok":
            cfg = {k:v for k,v in cfg.items() if k not in spectral}
        if cfg not in pool: pool.append(cfg)
    rng=random.Random(20261203+datasets.index(ds))
    while len(pool)<8:
        cfg=pool[0] | {k:rng.choice(v) for k,v in zip(keys,space[ds])}
        if method=="nofo": cfg |= dict(num_layers=rng.choice([1,2]),num_freq=rng.choice([8,16,32]))
        if cfg not in pool: pool.append(cfg)
    return pool[:8]

def train(method,cfg,seed,data,ix):
    e,u,x,y=data
    tr,va,_=ix
    seed_everything(seed)
    kw={k:cfg[k] for k in grok_keys}
    if method=="grok":
        net=official.GrokFormer(int(y.max())+1,x.size(1),**kw)
    else:
        net=GrokFormer_KAN(int(y.max())+1,x.size(1),**kw,**{k:cfg[k] for k in spectral},residual=True)
    net=net.cuda()
    net.apply(init_params)
    opt=torch.optim.Adam(net.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    best_loss=float("inf")
    best_acc=-1
    since=0
    start=time.monotonic()
    for epoch in range(1,cfg["epoch"]+1):
        net.train()
        opt.zero_grad()
        loss=F.cross_entropy(net(e,u,x)[tr],y[tr])
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            val=net(e,u,x)[va]
            ce=F.cross_entropy(val,y[va]).item()
            acc=(val.argmax(1)==y[va]).float().mean().item()
        if not np.isfinite(ce): raise ValueError("nonfinite validation loss")
        if acc>best_acc:
            best_acc=acc
            chosen=(epoch,ce,acc,{k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
        if ce<best_loss: best_loss,since=ce,0
        else: since+=1
        if since>=cfg["patience"]: break
    return chosen,epoch,time.monotonic()-start

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=datasets,required=True)
    p.add_argument("--seed",type=int,required=True)
    args=p.parse_args()
    ds,seed=args.dataset,args.seed
    if not 1<=seed<=10: raise ValueError(seed)
    mark=work/"matched"/ds
    mark.mkdir(parents=True,exist_ok=True)
    target=mark/f"{seed:02d}.json"
    if target.exists(): return
    e,u,x,y=torch.load(root/"data"/f"{ds}.pt",map_location="cpu")
    y=y.argmax(1) if y.ndim>1 and y.size(1)>1 else y.reshape(-1)
    data=tuple(t.cuda() for t in (e,u,x,y))
    nclass=int(y.max())+1
    seed_everything(seed)
    ix=[torch.as_tensor(i,dtype=torch.long) for i in get_split(ds,y,nclass,seed)]
    hashes=[hashlib.sha256(i.numpy().tobytes()).hexdigest() for i in ix]
    ix=[i.cuda() for i in ix]
    paper=base|next(commands(work/"upstream/run.sh","train.py",ds))
    results={}
    for method in ("grok","nofo"):
        selected=None
        rows=[]
        for candidate,cfg in enumerate(configs(ds,method,paper)):
            chosen,epochs,seconds=train(method,cfg,seed,data,ix)
            epoch,ce,acc,state=chosen
            row=dict(candidate=candidate,config=cfg,epoch=epoch,val_accuracy=acc,val_loss=ce,epochs=epochs,seconds=seconds)
            rows.append(row)
            print(ds,seed,method,row,flush=True)
            priority=(acc,-ce,-candidate)
            if selected is None or priority>selected[0]: selected=(priority,row,state)
        _,row,state=selected
        key=f"{method}_{seed:02d}"
        checkpoint=mark/(key+".pt")
        torch.save(state,checkpoint)
        results[method]={"candidates":rows,"selected":row,"checkpoint":checkpoint.name}
    # Write the choice before any test inference.
    record=dict(dataset=ds,seed=seed,split_hashes=hashes,split_sizes=[len(i) for i in ix],methods=results)
    choice=target.with_name(target.stem+".selection.json")
    choice.write_text(json.dumps(record,indent=2)+"\n")
    for method,m in results.items():
        cfg=m["selected"]["config"]
        kw={k:cfg[k] for k in grok_keys}
        net=(official.GrokFormer(nclass,x.size(1),**kw) if method=="grok" else
             GrokFormer_KAN(nclass,x.size(1),**kw,**{k:cfg[k] for k in spectral},residual=True)).cuda()
        net.load_state_dict(torch.load(mark/m["checkpoint"],map_location="cpu"))
        net.eval()
        with torch.no_grad():
            predictions=net(*data[:3])[ix[2]].argmax(1)
            m["test_accuracy"]=(predictions==data[3][ix[2]]).float().mean().item()
        np.savez_compressed(mark/(f"{method}_{seed:02d}_predictions.npz"),
                            indices=ix[2].cpu().numpy(),predictions=predictions.cpu().numpy(),
                            labels=data[3][ix[2]].cpu().numpy())
        m["parameters"]=sum(p.numel() for p in net.parameters())
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2)+"\n")
    tmp.replace(target)

if __name__=="__main__": main()

