"""Apply the locked validation-only criterion using exact integer hit counts."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
records = []
for seed in (41, 43):
    paired = {}
    configs = []
    for arm, rate in (("200", .0002), ("050", .00005)):
        d = root / f"XXLdev{arm}_seed{seed}_calib_locked"
        cfg = json.loads((d/"config.json").read_text())
        result = json.loads((d/"result.json").read_text())
        epochs = [e for e in map(json.loads,(d/"events.jsonl").read_text().splitlines()) if e["event"] == "epoch"]
        assert cfg["skip_test"] and "test" not in result and cfg["seed"] == seed and cfg["lr"] == rate
        assert cfg["world_size"] == 32 and cfg["parameters"] == 3227927564
        assert result["valid"]["count"] == 125265 and len(epochs) == result["stop_epoch"]
        assert result["valid"]["hits"] == max(e["valid"]["hits"] for e in epochs)
        assert (d/"best.pt").stat().st_size > 4 * cfg["parameters"]
        paired[arm] = {"hits":result["valid"]["hits"],"epoch":result["best_epoch"],"result_sha256":hashlib.sha256((d/"result.json").read_bytes()).hexdigest()}
        configs.append({k:v for k,v in cfg.items() if k not in {"lr","out"}})
    assert configs[0] == configs[1]
    records.append({"seed":seed,"arms":paired,"difference":paired["050"]["hits"]-paired["200"]["hits"]})
deltas = [r["difference"] for r in records]
low = min(deltas) > 0 and sum(deltas) * 1000 >= 2 * 125265
print(json.dumps({"selected":"low" if low else "original","validation_count":125265,"paired":records,"threshold_percentage_points":.10},indent=2))
