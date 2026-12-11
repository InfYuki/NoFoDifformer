import hashlib,json,importlib.util,sys
from pathlib import Path
import torch
from train import load_official_data,build,resolve_device,seed_everything
from types import SimpleNamespace
rows=[]
device=resolve_device("npu:9")
(e,u,x,y),parts=load_official_data("ogbn-arxiv",Path("data/nofo_cache"),0)
t=x[parts[0]]
x=(x-t.mean(0))/t.std(0).clamp_min(1e-6)
for seed,tag in [(42,"extend_baseline"),(43,"extend_baseline_seed43"),(44,"extend_baseline_seed44")]:
 p=Path("results")/tag/"best.pt"
 c=torch.load(p,map_location="cpu",weights_only=True)
 a=SimpleNamespace(**c["config"]);a.data=Path("data")
 assert a.mode=="baseline" and a.standardize and a.seed==seed and a.width==128
 seed_everything(seed,device)
 model=build(a,e,u,x,y,device)
 model.load_state_dict(c["state"]);model.eval()
 with torch.no_grad():
  pred=model(e.to(device),u.to(device),x.to(device)).argmax(1).cpu()
 row=dict(seed=seed,tag=tag,weight_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),epoch=c["epoch"])
 for k,idx in zip(("valid","test"),parts[1:]):
  n=len(idx);hits=int((pred[idx]==y[idx]).sum().item())
  row[k+"_hits"]=hits;row[k+"_n"]=n;row[k+"_pct"]=100*hits/n
 assert abs(row["valid_pct"]/100-c["validation"]) < 2e-6
 rows.append(row)
import statistics as s
summary=dict(rows=rows,mean_test_pct=s.mean(r["test_pct"] for r in rows),std_test_pct=s.stdev(r["test_pct"] for r in rows),mean_valid_pct=s.mean(r["valid_pct"] for r in rows),std_valid_pct=s.stdev(r["valid_pct"] for r in rows))
Path("locked_baseline.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary))
